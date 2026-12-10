"""Evaluate global cosine retrieval on a supplied MassSpecGym candidate pool."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ms_pred import common
from ms_pred.config import disable_tf32
from ms_pred.data import batch_spectra, load_splits, molecule_graph, molecule_inchi, read_spectrum
from ms_pred.mabnet.utils import dgl_to_pyg
from ms_pred.model import load_retrieval_model


class Molecules(Dataset):
    def __init__(self, smiles):
        self.smiles = smiles

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, index):
        return molecule_graph(molecule_inchi(self.smiles[index]))

    @staticmethod
    def collate(items):
        return dgl_to_pyg(dgl.batch(items))


class Spectra(Dataset):
    def __init__(self, names, directory, length):
        self.names = names
        self.directory = directory
        self.length = length

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        return read_spectrum(self.directory, self.names[index])

    def collate(self, items):
        return batch_spectra(items, self.length)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def score_candidates(model, frame, spectra, cache_path, batch_size, workers, device):
    query_ids, names = pd.factorize(frame.spec, sort=False)
    molecule_ids, smiles = pd.factorize(frame.smiles, sort=False)
    metadata = frame.drop_duplicates("spec").set_index("spec").loc[names]
    adducts = torch.tensor([common.ion2onehot_pos[a] for a in metadata.ionization], device=device)
    ce = torch.tensor(metadata.collision_energies.to_numpy(dtype=np.float32), device=device)
    spec_dataset = Spectra(names, spectra, model.hparams.spectrum_length)
    spec_loader = DataLoader(spec_dataset, batch_size=batch_size, num_workers=workers,
                             collate_fn=spec_dataset.collate)
    embeddings = torch.cat([model.encode_spectra(batch.to(device))
                            for batch in tqdm(spec_loader, desc="Spectra")])
    mol_dataset = Molecules(smiles)
    mol_loader = DataLoader(mol_dataset, batch_size=batch_size, num_workers=workers,
                            collate_fn=mol_dataset.collate)
    pooled = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32,
                                      shape=(len(smiles), model.hparams.hidden_size))
    start = 0
    for batch in tqdm(mol_loader, desc="Unique structures"):
        _, vectors = model.mol_encoder(batch.to(device))
        end = start + len(vectors)
        pooled[start:end] = vectors.cpu().numpy()
        start = end
    scores = np.empty(len(frame), dtype=np.float32)
    for start in range(0, len(frame), 4096):
        rows = slice(start, start + 4096)
        queries = torch.as_tensor(query_ids[rows], device=device)
        vectors = torch.as_tensor(pooled[molecule_ids[rows]], device=device)
        vectors = model.project_molecules(vectors, adducts[queries], ce[queries])
        scores[rows] = (vectors * embeddings[queries]).sum(dim=-1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite cosine scores")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "candidates", "split", "spectra", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--constraint", choices=("mass", "formula"), required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    disable_tf32()
    cols = ["spec", "smiles", "label", "ionization", "collision_energies"]
    frame = pd.read_csv(args.candidates, sep="\t", usecols=lambda column: column in cols)
    if "collision_energies" not in frame:
        frame["collision_energies"] = np.nan
    frame["collision_energies"] = pd.to_numeric(frame.collision_energies, errors="raise")
    if frame[["spec", "smiles", "label", "ionization"]].isna().any().any():
        raise ValueError("Candidate identity, adduct and label must be present")
    labels = frame.label.astype(str).str.lower().map({"true": True, "false": False,
                                                       "1": True, "0": False})
    if labels.isna().any():
        raise ValueError("Candidate labels must be Boolean or 1/0")
    frame["label"] = labels
    groups = frame.groupby("spec", sort=False)
    sizes = groups.size()
    if not groups.label.any().all() or not sizes.le(256).all():
        raise ValueError("Each spectrum must have a positive and at most 256 candidates")
    for key in ("ionization", "collision_energies"):
        if not groups[key].nunique(dropna=False).eq(1).all():
            raise ValueError(f"Conflicting {key} values within a query")
    split = load_splits(args.split)
    if not len(frame) or set(sizes.index) != set(split.loc[split.split.eq("test"), "name"]):
        raise ValueError("Candidate query IDs must equal the test IDs in the supplied split")

    model = load_retrieval_model(args.checkpoint).to(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=str(args.out)) as cache:
        frame["score"] = score_candidates(model, frame, args.spectra,
                                          Path(cache) / "mol.npy", args.batch_size,
                                          args.workers, args.device)
    true_scores = frame.loc[frame.label].groupby("spec").score.max()
    threshold = frame.spec.map(true_scores)
    higher = frame.score.gt(threshold).groupby(frame.spec).sum()
    tied_negatives = (frame.score.eq(threshold) & ~frame.label).groupby(frame.spec).sum()
    ranks = (higher + 1).rename("rank").to_frame()
    ranks["rank_conservative"] = ranks["rank"] + tied_negatives
    ranks["n_candidates"] = sizes
    ranks["target_score"] = true_scores
    ranks.to_csv(args.out / "per_query.tsv", sep="\t")
    np.save(args.out / "scores.npy", frame.score.to_numpy())
    result = {
        "constraint": args.constraint,
        "candidates_sha256": file_sha256(args.candidates),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "n_queries": len(ranks),
        "n_candidates": len(frame),
        "max_candidates_per_query": int(sizes.max()),
        "tie_policy": "rank = 1 + count of candidates scoring strictly above the target",
        "hit_percent": {f"Hit@{k}": 100 * float(ranks["rank"].le(k).mean()) for k in (1, 5, 20)},
    }
    content = json.dumps(result, indent=2)
    (args.out / "metrics.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
