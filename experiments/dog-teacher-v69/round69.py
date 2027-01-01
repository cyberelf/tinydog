"""Check numerical sensitivity on fixed unlabelled blocks sampled before scoring."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from assets69 import RES
from cache11 import CACHE, index
from encode69 import WAVE, Semantic, Separator, infer, parameters
from learning import save


def audit(part, a):
    cache = CACHE / part
    path = cache / "sep69_0.npy"
    if not path.exists():
        path = path.with_suffix(".partial")
        good = int(path.with_suffix(".position").read_text())
    else:
        good = len(index(part)["chunks"])
    ids = np.arange(0, 128, 8)
    assert good > ids.max()
    half = np.load(path, mmap_mode="r")[ids]
    inp = np.memmap(cache / "pcm.bin", dtype="f", mode="r").reshape(-1, WAVE)
    full = Separator(*parameters(a.assets), False)
    net = Semantic(a.v8 / "yamnet.h5", "cpu")
    y = []
    for j in ids:
        y.append(infer(full, net, inp[j], 0))
        print(part, j, time.strftime("%T"), flush=True)
    y = np.stack(y)
    if not np.isfinite(y).all():
        raise ValueError("precision")

    def dog(z):
        return z[:, :, 1, 69:76].max(-1)

    diff = abs(dog(y) - dog(half))
    result = dict(
        blocks=len(ids),
        rows=diff.size,
        maximum=float(diff.max()),
        mean=float(diff.mean()),
        flips={
            str(t): int(((dog(y) >= t) != (dog(half) >= t)).sum())
            for t in [0.01, 0.1, 0.5]
        },
    )
    np.savez(cache / "round69.npz", ids=ids, full=y)
    print(result, flush=True)
    save(result, RES / (part + "_precision69.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    mx.set_cache_limit(180 * 1024**2)
    audit(args.part, args)
