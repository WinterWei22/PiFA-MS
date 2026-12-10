"""Convert SIRIUS spectra and generate optional MAGMa-style training masks."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from ms_pred import common
from ms_pred.config import read_config
from ms_pred.data import load_labels, molecule_inchi, read_spectrum
from ms_pred.magma.fragmentation import FragmentEngine


def format_spectrum(precursor, peaks, length, source):
    if not np.isfinite(precursor) or precursor <= 0:
        raise ValueError(f"Missing or invalid precursor in {source}")
    peaks = np.asarray(peaks, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(peaks).all():
        raise ValueError(f"Invalid peaks in {source}")
    peaks = peaks[(peaks[:, 0] > 0) & (peaks[:, 0] <= precursor + 1) & (peaks[:, 1] > 0)]
    if not len(peaks):
        raise ValueError(f"No usable peaks in {source}")
    order = np.argsort(-peaks[:, 1], kind="stable")[:length - 1]
    peaks = peaks[order]
    peaks[:, 1] /= peaks[:, 1].max()
    peaks = peaks[np.argsort(peaks[:, 0], kind="stable")]
    return {"prec_mz": precursor, "raw_spec": peaks.tolist()}


def convert_ms(path, length):
    precursor = None
    by_mz = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(">parentmass "):
            precursor = float(line.split()[1])
        elif line and line[0] not in ">#":
            mz, intensity = map(float, line.split()[:2])
            key = round(mz, 4)
            if key not in by_mz or intensity > by_mz[key][1]:
                by_mz[key] = (mz, intensity)
    if precursor is None:
        raise ValueError(f"Missing or invalid precursor in {path}")
    return format_spectrum(precursor, list(by_mz.values()), length, path)


def write_spectrum(directory, name, record):
    (directory / f"pred_{name}.json").write_text(json.dumps(record), encoding="utf-8")


def import_massspecgym(tsv, labels, split, spectra, length):
    data = pd.read_csv(tsv, sep="\t")
    if data.identifier.isna().any() or data.identifier.duplicated().any():
        raise ValueError("MassSpecGym identifiers must be non-empty and unique")
    spectra.mkdir(parents=True, exist_ok=False)
    for row in tqdm(data.itertuples(index=False), total=len(data), desc="Import MassSpecGym"):
        peaks = np.column_stack((str(row.mzs).split(","), str(row.intensities).split(",")))
        record = format_spectrum(float(row.precursor_mz), peaks, length, row.identifier)
        write_spectrum(spectra, row.identifier, record)
    renamed = {"identifier": "spec", "adduct": "ionization",
               "collision_energy": "collision_energies"}
    columns = ["spec", "smiles", "inchikey", "ionization", "collision_energies"]
    metadata = data.rename(columns=renamed).reindex(columns=columns)
    metadata.to_csv(labels, sep="\t", index=False, mode="x")
    folds = data[["identifier", "fold"]].rename(columns={"identifier": "name", "fold": "split"})
    folds.to_csv(split, sep="\t", index=False, mode="x")


@lru_cache(maxsize=16384)
def connectivity_key(smiles):
    return Chem.InchiToInchiKey(molecule_inchi(smiles)).split("-")[0]


def import_candidates(source, destination, frame):
    with source.open(encoding="utf-8") as stream:
        candidates = json.load(stream)
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["spec", "smiles", "label", "ionization", "collision_energies"])
        for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Import candidates"):
            pool = candidates[row.smiles]
            positives = [connectivity_key(candidate) == row.inchikey.split("-")[0]
                         for candidate in pool]
            if not any(positives) or len(pool) > 256:
                raise ValueError(f"Invalid candidate set for {row.spec}")
            writer.writerows((row.spec, candidate, positive, row.ionization, row.collision_energies)
                             for candidate, positive in zip(pool, positives))


def generate_masks(engine, peaks, adduct, config):
    _, fragments, _, masses, costs = engine.get_frag_masses()
    matches = set()
    top = np.argsort(-peaks[:, 1], kind="stable")[:config["top_peaks"]]
    for mz in peaks[top, 0]:
        neutral = float(mz) - common.ion2mass[adduct]
        if neutral <= 0:
            continue
        errors = np.abs(masses - neutral)
        min_error = errors.min()
        if min_error * 1e6 / neutral <= config["tolerance_ppm"]:
            closest = np.flatnonzero(errors == min_error)
            for i in closest[costs[closest] == costs[closest].min()]:
                matches.add(int(fragments[i]))
    masks = np.zeros((len(matches), engine.natoms), dtype=np.int8)
    for i, fragment in enumerate(sorted(matches)):
        atoms, _ = engine.get_present_atoms(fragment)
        masks[i, atoms] = 1
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--spectra", required=True, type=Path, help="Processed JSON directory")
    parser.add_argument("--ms-dir", type=Path, help="Optional SIRIUS .ms directory to convert")
    parser.add_argument("--massspecgym-tsv", type=Path,
                        help="Import the official TSV and create labels, split, and spectrum files")
    parser.add_argument("--fragment-masks", type=Path, help="Optional output HDF5 for training")
    parser.add_argument("--candidate-json", type=Path, help="Official SMILES-to-candidates JSON")
    parser.add_argument("--candidate-tsv", type=Path, help="Output path for converted test candidates")
    args = parser.parse_args()
    if args.ms_dir and args.massspecgym_tsv:
        parser.error("Choose one spectrum source")
    if bool(args.candidate_json) != bool(args.candidate_tsv):
        parser.error("--candidate-json and --candidate-tsv are used together")
    if not any((args.ms_dir, args.massspecgym_tsv, args.fragment_masks, args.candidate_json)):
        parser.error("Specify a spectrum, mask, or candidate preparation operation")
    config = read_config(args.config)
    if args.massspecgym_tsv:
        import_massspecgym(args.massspecgym_tsv, args.labels, args.split,
                          args.spectra, config["spectrum_length"])
    frame = load_labels(args.labels, args.split)
    if args.ms_dir:
        args.spectra.mkdir(parents=True, exist_ok=False)
        for name in tqdm(frame.spec, desc="Convert spectra"):
            record = convert_ms(args.ms_dir / f"{name}.ms", config["spectrum_length"])
            write_spectrum(args.spectra, name, record)
    if args.candidate_json:
        import_candidates(args.candidate_json, args.candidate_tsv, frame[frame.split.eq("test")])
    if args.fragment_masks:
        settings = config["fragment_annotation"]
        train = frame[frame.split.eq("train")]
        args.fragment_masks.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(args.fragment_masks, "x") as stream:
            stream.attrs["annotation_settings"] = json.dumps(settings)
            for smiles, group in tqdm(train.groupby("smiles", sort=False), desc="Fragment graphs"):
                engine = FragmentEngine(molecule_inchi(smiles),
                                        max_tree_depth=settings["max_tree_depth"],
                                        max_broken_bonds=settings["max_broken_bonds"],
                                        mol_str_type="inchi")
                engine.generate_fragments()
                for row in group.itertuples(index=False):
                    _, peaks = read_spectrum(args.spectra, row.spec)
                    masks = generate_masks(engine, peaks, row.ionization, settings)
                    if len(masks):
                        stream.create_dataset(row.spec, data=masks, compression="gzip")


if __name__ == "__main__":
    main()
