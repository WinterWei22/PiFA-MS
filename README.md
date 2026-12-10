# PiFA for MassSpecGym

Small-molecule tandem mass spectrum retrieval for [Physics-Informed Fine-Grained Alignment for Structure Elucidation in Mass Spectrometry](https://arxiv.org/abs/2612.14462v1). PiFA aligns spectra with molecules globally and uses simulated fragments during training to guide fine-grained alignment between spectral peaks and atoms. At test time, it ranks predefined mass- or formula-constrained candidates by global embedding cosine similarity.

## Setup

### Environment

On Linux, create the conda environment and install PiFA:

```sh
conda env create -f environment.yml
conda activate pifa
python -m pip install --no-deps -e .
```

### Data and pretrained weights

Download `ssl_model.ckpt` from [DreaMS](https://huggingface.co/roman-bushuiev/DreaMS/tree/main) and the original `data/MassSpecGym.tsv` and candidate files from [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/tree/main/data). Put the files under `weights/` and `data/`, respectively. The original benchmark candidate JSON filenames are `MassSpecGym_retrieval_candidates_mass.json` and `MassSpecGym_retrieval_candidates_formula.json`.

Run these commands to prepare spectra, training fragment masks, and both test candidate sets.

```sh
pifa-prepare --config configs/massspecgym.yaml \
  --massspecgym-tsv data/MassSpecGym.tsv \
  --labels data/labels.tsv --split data/split.tsv --spectra data/spectra \
  --fragment-masks data/fragment_masks.hdf5

for constraint in mass formula; do
  pifa-prepare --config configs/massspecgym.yaml \
    --labels data/labels.tsv --split data/split.tsv --spectra data/spectra \
    --candidate-json "data/MassSpecGym_retrieval_candidates_${constraint}.json" \
    --candidate-tsv "data/candidates_${constraint}.tsv"
done
```

If you already have processed spectra, HDF5 fragment masks, and candidate TSVs, pass their paths directly to the commands below.

## Train and evaluate

```sh
pifa-train --config configs/massspecgym.yaml \
  --labels data/labels.tsv --split data/split.tsv --spectra data/spectra \
  --fragment-masks data/fragment_masks.hdf5 \
  --dreams-checkpoint weights/ssl_model.ckpt --out runs/pifa-seed1

for constraint in mass formula; do
  pifa-evaluate --checkpoint runs/pifa-seed1/best.ckpt \
    --split data/split.tsv --spectra data/spectra \
    --candidates "data/candidates_${constraint}.tsv" --constraint "$constraint" \
    --out "runs/pifa-seed1/eval_${constraint}"
done
```

Training saves the best checkpoint as `best.ckpt`. Evaluation writes `metrics.json` with Hit@1, Hit@5, and Hit@20, plus per-query ranks.
