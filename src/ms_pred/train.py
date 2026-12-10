"""Train with official MassSpecGym training and validation splits."""

import argparse
from pathlib import Path

import h5py
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader
import yaml

from ms_pred.config import disable_tf32, read_config
from ms_pred.data import TrainingDataset, load_labels
from ms_pred.model import PiFA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "labels", "split", "spectra", "fragment-masks",
                 "dreams-checkpoint", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    with h5py.File(args.fragment_masks, "r") as stream:
        if not len(stream):
            parser.error("The fragment mask file is empty")
    disable_tf32()
    pl.seed_everything(config["seed"], workers=True)
    frame = load_labels(args.labels, args.split)
    loaders = []
    for split in ("train", "val"):
        subset = frame[frame.split.eq(split)]
        if subset.empty:
            raise ValueError(f"No {split} spectra")
        dataset = TrainingDataset(subset, args.spectra, config["spectrum_length"],
                                  args.fragment_masks if split == "train" else None)
        loaders.append(DataLoader(dataset, batch_size=config["batch_size"],
                                  shuffle=split == "train", num_workers=args.workers,
                                  persistent_workers=args.workers > 0, collate_fn=dataset.collate))
    model = PiFA(dreams_checkpoint=args.dreams_checkpoint, steps_per_epoch=len(loaders[0]),
                 spectrum_length=config["spectrum_length"], **config["model"])
    args.out.mkdir(parents=True, exist_ok=False)
    config["inputs"] = {key: str(getattr(args, key).resolve()) for key in
                        ("labels", "split", "spectra", "fragment_masks", "dreams_checkpoint")}
    (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    checkpoint = ModelCheckpoint(dirpath=str(args.out), filename="best", save_last=True,
                                 monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        accelerator="gpu" if args.device == "cuda" else "cpu", devices=1,
        max_epochs=config["max_epochs"], precision=32,
        gradient_clip_val=config["gradient_clip_value"], gradient_clip_algorithm="value",
        callbacks=[checkpoint, EarlyStopping(monitor="val_loss", patience=config["patience"])],
        logger=CSVLogger(str(args.out), name="metrics"),
    )
    trainer.fit(model, loaders[0], loaders[1])


if __name__ == "__main__":
    main()
