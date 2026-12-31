"""Screen cached short sequences acoustically with a fixed, general tagger.
Kept candidates are weak training observations and never a reference set.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from assets24 import STORE
from corpus24 import inputs, wave
from semantic import Semantic


def run(v8, device):
    net = Semantic(v8 / "yamnet.h5", device)
    rows, x = inputs()
    keep = np.load(STORE / "screen24.npy")
    vec = []
    meta = []
    buff = []
    for i in np.flatnonzero(keep):
        y = wave(rows[i], x)
        end = max(0, len(y) - 16000)
        starts = np.unique(np.r_[np.arange(0, end, 3200, dtype=int), end])
        for start in starts:
            q = y[start : start + 16000]
            buff.append(np.pad(q, (0, 16000 - len(q))))
            meta.append([i, start])
        if len(buff) >= 112:
            vec.append(net.infer(np.stack(buff))[0])
            buff = []
            if len(vec) % 30 == 0:
                print(len(meta), time.strftime("%T"), flush=True)
    if buff:
        vec.append(net.infer(np.stack(buff))[0])
    p = np.vstack(vec)
    meta = np.array(meta)
    if len(meta) != len(p) or p.shape[1] != 521 or not np.isfinite(p).all():
        raise ValueError("grid")
    np.savez(STORE / "scores24.npz", id=meta[:, 0], t=meta[:, 1], p=p)
    a = np.flatnonzero(np.r_[True, np.diff(meta[:, 0]) != 0])
    peak = np.maximum.reduceat(p, a, axis=0)
    for k in [69, 70, 71, 72, 73, 74, 75, 0, 132]:
        print(k, np.quantile(peak[:, k], [0.1, 0.25, 0.5, 0.75, 0.9]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    run(args.v8, args.device)
