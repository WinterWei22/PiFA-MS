from pathlib import Path

import torch
import yaml


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def disable_tf32():
    # Rounding in the high-frequency m/z Fourier features changes embeddings.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
