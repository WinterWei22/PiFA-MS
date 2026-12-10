"""Shared spectrum and molecular inputs for training and retrieval."""

import json
import os
from functools import lru_cache
from pathlib import Path

import dgl
import h5py
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from ms_pred import common
from ms_pred.mabnet.utils import dgl_to_pyg
from ms_pred.magma.fragmentation import FragmentEngine, MAX_BONDS


def molecule_inchi(smiles):
    mol = Chem.MolFromSmiles(smiles)
    inchi = Chem.MolToInchi(mol) if mol is not None else ""
    if not inchi:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    return inchi


@lru_cache(maxsize=4096)
def molecule_graph(inchi):
    engine = FragmentEngine(inchi, mol_str_type="inchi")
    orders, bonds = engine.get_present_edges(engine.get_root_frag())
    edges = torch.as_tensor(np.asarray(bonds, dtype=np.int64).reshape(-1, 2))
    src, dst = edges.T
    graph = dgl.graph((torch.cat((src, dst)), torch.cat((dst, src))),
                      num_nodes=engine.natoms)
    atom_types = np.stack([common.element_to_position[a] for a in engine.atom_symbols])
    hydrogens = torch.eye(common.MAX_H)[torch.as_tensor(engine.atom_hs, dtype=torch.long)]
    graph.ndata["h"] = torch.cat((torch.from_numpy(atom_types).float(), hydrogens), dim=1)
    bond_types = torch.as_tensor(list(orders) * 2, dtype=torch.long)
    graph.edata["e"] = torch.eye(MAX_BONDS)[bond_types]
    graph.edata["e_ind"] = bond_types
    return graph


def read_spectrum(directory, name):
    path = Path(directory) / f"pred_{name}.json"
    with path.open(encoding="utf-8") as stream:
        record = json.load(stream)
    precursor = float(record["prec_mz"])
    peaks = np.asarray(record["raw_spec"], dtype=np.float32)
    if (not np.isfinite(precursor) or precursor <= 0 or not len(peaks)
            or peaks.ndim != 2 or peaks.shape[1] != 2 or not np.isfinite(peaks).all()
            or (peaks[:, 0] <= 0).any() or (peaks[:, 1] < 0).any()
            or peaks[:, 1].max() > 1.00001):
        raise ValueError(f"Invalid spectrum or intensities outside [0, 1]: {path}")
    return precursor, peaks


def batch_spectra(records, length):
    values = torch.zeros(len(records), length, 2)
    for i, (precursor, peaks) in enumerate(records):
        values[i, 0] = torch.tensor([precursor, 1.1])
        selected = peaks[:length - 1]
        values[i, 1:1 + len(selected)] = torch.from_numpy(selected)
    return values


def load_splits(path):
    frame = pd.read_csv(path, sep="\t", usecols=["name", "split"])
    if frame.name.isna().any() or frame.name.duplicated().any():
        raise ValueError("The split table must have one unique name per spectrum")
    if not frame.split.isin(["train", "val", "test"]).all():
        raise ValueError("Split values must be train, val, or test")
    return frame


def load_labels(path, split_path):
    frame = pd.read_csv(path, sep="\t")
    required = {"spec", "smiles", "inchikey", "ionization"}
    if not required <= set(frame) or frame[list(required)].isna().any().any():
        raise ValueError(f"Labels must contain non-empty columns {sorted(required)}")
    if "collision_energies" not in frame:
        frame["collision_energies"] = np.nan
    frame["collision_energies"] = pd.to_numeric(frame.collision_energies, errors="raise")
    split = load_splits(split_path)
    frame = frame.merge(split, left_on="spec", right_on="name", how="right",
                        validate="one_to_one")
    if frame.spec.isna().any():
        raise ValueError("Some official split IDs are missing from labels")
    keys = frame.inchikey.str.split("-").str[0]
    if frame.groupby(keys).split.nunique().gt(1).any():
        raise ValueError("Molecular connectivity appears in multiple splits")
    return frame


class TrainingDataset(Dataset):
    def __init__(self, frame, spectra, length, fragment_masks=None):
        self.rows = list(frame.itertuples(index=False))
        self.spectra = Path(spectra)
        self.length = length
        self.fragment_masks = fragment_masks
        self._masks = None
        self._mask_pid = None
        self.inchis = {s: molecule_inchi(s) for s in frame.smiles.unique()}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        graph = molecule_graph(self.inchis[row.smiles])
        fragments = None
        if self.fragment_masks is not None:
            if self._mask_pid != os.getpid():
                if self._masks is not None:
                    self._masks.close()
                self._masks = h5py.File(self.fragment_masks, "r")
                self._mask_pid = os.getpid()
            fragments = np.empty((0, graph.num_nodes()), dtype=np.int8)
            if row.spec in self._masks:
                fragments = self._masks[row.spec][()]
                if (fragments.ndim != 2 or fragments.shape[1] != graph.num_nodes()
                        or not np.isin(fragments, [-1, 0, 1]).all()):
                    raise ValueError(f"Invalid fragment mask shape or values for {row.spec}")
        return graph, read_spectrum(self.spectra, row.spec), row, fragments

    def collate(self, items):
        graphs, spectra, rows, fragments = zip(*items)
        keys = np.asarray([row.inchikey for row in rows])
        same_molecule = keys[:, None] == keys[None, :]
        result = {
            "graph": dgl_to_pyg(dgl.batch(graphs)),
            "spectra": batch_spectra(spectra, self.length),
            "adducts": torch.tensor([common.ion2onehot_pos[row.ionization] for row in rows]),
            "collision_energies": torch.tensor([row.collision_energies for row in rows],
                                               dtype=torch.float32),
            "same_molecule": torch.from_numpy(same_molecule),
        }
        if self.fragment_masks is not None:
            masks = torch.zeros(len(items), max(len(f) for f in fragments),
                                max(g.num_nodes() for g in graphs), dtype=torch.bool)
            for i, f in enumerate(fragments):
                masks[i, :f.shape[0], :f.shape[1]] = torch.from_numpy(f == 1)
            result["fragment_masks"] = masks
        return result
