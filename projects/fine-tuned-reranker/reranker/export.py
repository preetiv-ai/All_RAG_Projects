"""Halve the size of a saved model (float32 to float16) before uploading it.

Run: python -m reranker.export model
"""
import sys

import torch
from safetensors.torch import load_file, save_file

from .data import ROOT


def main():
    path = ROOT / sys.argv[1] / "model.safetensors"
    weights = load_file(path)
    save_file({k: v.half() if v.dtype == torch.float32 else v for k, v in weights.items()}, path, metadata={"format": "pt"})
    print(f"{path}: {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
