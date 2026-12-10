"""PiFA dual encoders and the MassSpecGym training objective."""

from pathlib import Path
from math import inf, isfinite

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ms_pred import common
from ms_pred.DreaMS.dreams.models.dreams.dreams import DreaMS
from ms_pred.mabnet.egt.egt_model import EdgeEnhancedGraphTransformer2D


def projection(input_dim, output_dim, dropout):
    return nn.Sequential(
        nn.Linear(input_dim, output_dim), nn.Dropout(dropout), nn.ReLU(),
        nn.Linear(output_dim, output_dim), nn.Dropout(dropout), nn.ReLU(),
        nn.Linear(output_dim, output_dim),
    )


class MoleculeEncoder(nn.Module):
    def __init__(self, hidden_size, heads, layers, edge_update, dropout):
        super().__init__()
        self.mol_encoder = EdgeEnhancedGraphTransformer2D(
            input_node_dim=common.ELEMENT_DIM + common.MAX_H,
            hidden_dim=hidden_size, num_heads=heads, num_layers=layers,
            edge_update=edge_update, dropout=dropout,
        )

    def forward(self, graph):
        return self.mol_encoder(graph)


class PiFA(pl.LightningModule):
    def __init__(self, *, dreams_checkpoint=None, dreams_hparams=None,
                 hidden_size=512, mabnet_heads=16, mabnet_layers=4,
                 edge_update=True, projection_dim=512, dropout=0.1,
                 temperature=0.07, lr=3e-4, warmup_steps=1000,
                 lr_decay_rate=0.825, weight_decay=1e-5, unfreeze_epoch=3,
                 local_start_epoch=10, local_threshold=0.5,
                 local_inverse_temperature=5.0, global_weight=1.0,
                 local_weight=0.5, frag_supervised_weight=0.03,
                 spectrum_length=64, steps_per_epoch=1):
        super().__init__()
        if any(not isfinite(weight) or weight <= 0
               for weight in (global_weight, local_weight, frag_supervised_weight)):
            raise ValueError("PiFA requires positive global, local, and fragment loss weights")
        self.save_hyperparameters(ignore=["dreams_checkpoint", "dreams_hparams"])
        if dreams_hparams is None:
            if dreams_checkpoint is None:
                raise ValueError("Supply the DreaMS SSL checkpoint")
            self.spec_encoder = DreaMS.load_from_checkpoint(
                str(dreams_checkpoint), map_location="cpu"
            )
        else:
            self.spec_encoder = DreaMS(**dreams_hparams)
        self.hparams["dreams_hparams"] = dict(self.spec_encoder.hparams)
        for name in ("ff_out", "mz_masking_loss", "ro_out"):
            if hasattr(self.spec_encoder, name):
                delattr(self.spec_encoder, name)

        self.mol_encoder = MoleculeEncoder(hidden_size, mabnet_heads, mabnet_layers,
                                           edge_update, dropout)
        adduct_dim = len(common.ion2onehot_pos)
        ce_dim = common.COLLISION_PE_DIM
        self.adduct_embedder = nn.Parameter(torch.eye(adduct_dim), requires_grad=False)
        self.collision_embedder_denominators = nn.Parameter(
            common.COLLISION_PE_SCALAR ** (2 * torch.arange(ce_dim // 2) / ce_dim),
            requires_grad=False,
        )
        self.collision_embed_merged = nn.Parameter(torch.zeros(ce_dim), requires_grad=False)
        self.spec_projection = projection(self.spec_encoder.d_model, projection_dim, dropout)
        self.mol_projection = projection(hidden_size + adduct_dim + ce_dim, projection_dim, dropout)
        self.atom_projection = projection(hidden_size + adduct_dim + ce_dim, projection_dim, dropout)

    def encode_spectra(self, spectra):
        return F.normalize(self.spec_projection(self.spec_encoder(spectra)[:, 0]), dim=-1)

    def metadata_features(self, adducts, collision_energies):
        phase = collision_energies[:, None] / self.collision_embedder_denominators
        ce = torch.cat((phase.sin(), phase.cos()), dim=-1)
        ce = torch.where(ce.isnan(), self.collision_embed_merged, ce)
        return torch.cat((self.adduct_embedder[adducts], ce), dim=-1)

    def project_molecules(self, pooled, adducts, collision_energies):
        metadata = self.metadata_features(adducts, collision_energies)
        return F.normalize(self.mol_projection(torch.cat((pooled, metadata), dim=-1)), dim=-1)

    def on_train_epoch_start(self):
        frozen = self.current_epoch < self.hparams.unfreeze_epoch
        self.spec_encoder.requires_grad_(not frozen)
        self.spec_encoder.train(not frozen)

    def global_loss(self, spec, mol, same_molecule):
        logits = spec @ mol.T / self.hparams.temperature
        duplicate = same_molecule.clone()
        duplicate.fill_diagonal_(False)
        logits = logits.masked_fill(duplicate, -inf)
        labels = torch.arange(len(spec), device=spec.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    def local_losses(self, peaks, atoms, peak_mask, atom_mask, fragments):
        scores = peaks @ atoms.transpose(1, 2)
        allowed_atoms = atom_mask[:, None, :]
        minimum = scores.masked_fill(~allowed_atoms, inf).amin(dim=-1, keepdim=True)
        maximum = scores.masked_fill(~allowed_atoms, -inf).amax(dim=-1, keepdim=True)
        similarity = (scores - minimum) / (maximum - minimum + 1e-8)
        similarity = similarity.masked_fill(~allowed_atoms | ~peak_mask[:, :, None], 0)

        fragment_loss = similarity.new_zeros(())
        if fragments.size(1):
            count = fragments.sum(-1, keepdim=True)
            membership = fragments.to(similarity.dtype) / count.clamp(min=1)
            coverage = similarity @ membership.transpose(1, 2)  # Eq. (5), before thresholding
            best = coverage.masked_fill(~peak_mask[:, :, None], 0).amax(dim=1)
            valid = count.squeeze(-1) > 0
            fragment_loss = -(best.clamp(min=1e-8).log() * valid).sum() / valid.sum().clamp(min=1)

        sparse = similarity.masked_fill(similarity <= self.hparams.local_threshold, 0)
        alignment = sparse / (sparse.sum(dim=-1, keepdim=True) + 1e-8)
        context = F.normalize(alignment @ atoms, dim=-1)
        peaks = F.normalize(peaks, dim=-1)
        logits = (peaks @ context.transpose(1, 2)) * self.hparams.local_inverse_temperature
        length = logits.size(-1)
        targets = torch.arange(length, device=logits.device).expand_as(peak_mask)[peak_mask]
        losses = []
        for direction in (logits, logits.transpose(1, 2)):
            direction = direction.masked_fill(~peak_mask[:, None, :], -inf)
            losses.append(F.cross_entropy(direction[peak_mask], targets))
        return (losses[0] + losses[1]) / 2, fragment_loss

    def training_step(self, batch, batch_idx):
        spectra, graph = batch["spectra"], batch["graph"]
        spec_tokens = self.spec_projection(self.spec_encoder(spectra))
        atoms, mol = self.mol_encoder(graph)
        metadata = self.metadata_features(batch["adducts"], batch["collision_energies"])
        mol_embed = F.normalize(self.mol_projection(torch.cat((mol, metadata), dim=-1)), dim=-1)
        global_loss = self.global_loss(F.normalize(spec_tokens[:, 0], dim=-1),
                                       mol_embed, batch["same_molecule"])
        self.log("train/global_loss", global_loss)
        loss = self.hparams.global_weight * global_loss
        if self.current_epoch >= self.hparams.local_start_epoch:
            atom_embed = self.atom_projection(torch.cat((atoms, metadata[graph.batch]), dim=-1))
            atoms = pad_sequence(torch.split(atom_embed, torch.bincount(graph.batch).tolist()),
                                 batch_first=True)
            atom_mask = torch.arange(atoms.size(1), device=atoms.device) < torch.bincount(graph.batch)[:, None]
            local_loss, fragment_loss = self.local_losses(
                spec_tokens[:, 1:], atoms, spectra[:, 1:, 0] > 0, atom_mask,
                batch["fragment_masks"],
            )
            self.log("train/local_loss", local_loss)
            self.log("train/fragment_loss", fragment_loss)
            loss = loss + self.hparams.local_weight * local_loss
            loss = loss + self.hparams.frag_supervised_weight * fragment_loss
        return loss

    def validation_step(self, batch, batch_idx):
        _, pooled = self.mol_encoder(batch["graph"])
        spec = self.encode_spectra(batch["spectra"])
        mol = self.project_molecules(pooled, batch["adducts"], batch["collision_energies"])
        self.log("val_loss", self.global_loss(spec, mol, batch["same_molecule"]),
                 batch_size=len(spec))

    def configure_optimizers(self):
        params = self.hparams
        optimizer = torch.optim.Adam(self.parameters(), lr=params.lr, weight_decay=params.weight_decay)

        def lr_factor(step):
            if step < params.warmup_steps:
                return step / params.warmup_steps
            epochs = (step - params.warmup_steps) // params.steps_per_epoch
            return params.lr_decay_rate ** epochs

        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "interval": "step"}}


def load_retrieval_model(checkpoint):
    """Load a checkpoint produced by PiFA training."""
    payload = torch.load(str(Path(checkpoint)), map_location="cpu")
    hparams = payload["hyper_parameters"]
    if "dreams_hparams" not in hparams:
        raise ValueError("Expected a checkpoint produced by pifa-train")
    model = PiFA(**hparams)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval()
