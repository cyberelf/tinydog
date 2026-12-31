"""Extract the EMA parameters using the weights-only PyTorch reader."""

import sys

import torch
from audio4 import ROOT, digest
from safetensors.torch import save_file


def convert(name):
    raw = torch.load(
        name + "_stage2.ckpt", map_location="cpu", mmap=True, weights_only=True
    )
    values = raw["teacher"]
    w = {
        k: t.half().contiguous().clone()
        for k, t in sorted(values.items())
        if not k.endswith("num_batches_tracked")
    }
    path = ROOT / "weights" / (name + ".safetensors")
    save_file(w, str(path))
    print(name, len(w), digest(path), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        convert(name)
