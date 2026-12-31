"""Cache all acoustic inputs sequentially with a single PCM read per source partition."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cache11 import BLOCK, CACHE, HOP, compute, network
from learning import ROOT
from soundtags import extract

ORDER = ["yam", "atst", "passt", "mn10", "mn40", "cp_atst", "cp_passt", "cp_beats"]


def compute_all(part, v8, device, assets, wide=True):
    folder = CACHE / part
    pending = [k for k in ORDER if not (folder / (k + ".done")).exists()]
    if pending:
        x = np.fromfile(folder / "pcm.bin", dtype="f").reshape(-1, HOP * BLOCK)
        for k in pending:
            net = network(k, v8, device)
            compute(part, k, net, 6 if k in ("mn40", "cp_beats") else 14, blocks=x)
            del net
            if device == "mps":
                torch.mps.empty_cache()
        del x
    if wide:
        keys = [
            k
            for k in ["m2d", "asit", "asbeats"]
            if not (folder / (k + ".bin")).exists()
        ]
        if keys:
            extract(keys, [part], assets, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+")
    p.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    p.add_argument("--device", default="cpu")
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--base-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    for part in a.parts:
        compute_all(part, a.v8, a.device, a.assets, not a.base_only)
