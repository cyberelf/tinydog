"""Rebuild additional scores in V67's isolated acoustic cache, or run a raw WAV."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE
from check67 import SOURCES
from learning import save
from lock72 import forbid as audit
from run68 import names
from run87 import RES, classify, predict, prepare
from single67 import single


def replay(branch, v8, assets, device, reuse=False):
    p = SOURCES[branch]
    cache = "blind67_" + branch
    if not (CACHE / cache / "manifest.json").exists():
        raise ValueError("run check67.py first")
    if reuse:
        inputs = (
            ["sep27.npy", "stem27.npy", "separated27.done"]
            if branch == "home"
            else ["speech29.npy", "eff18.npy"]
        )
        for f in inputs:
            dst = CACHE / cache / f
            src = (CACHE / p / f).resolve(strict=True)
            if not dst.exists():
                dst.symlink_to(src)
            if dst.resolve() != src:
                raise ValueError("different existing feature file")
    ref = classify(p, branch)
    old = {k: np.load(CACHE / p / (k + ".npy")) for k in names(branch)}
    sys.addaudithook(audit)
    prepare(cache, branch, assets, v8, device)
    z = classify(cache, branch)
    detail = {}
    for k, v in old.items():
        a = np.load(CACHE / cache / (k + ".npy"))
        if v.shape != a.shape or not np.isfinite(a).all():
            raise ValueError(k)
        detail[k] = float(abs(a - v).max())
    result = dict(
        windows=len(z),
        flips=int(((ref >= 0) != (z >= 0)).sum()),
        maximum=float(abs(z - ref).max()),
        heads=detail,
    )
    print(branch, result, flush=True)
    if result["flips"] or result["maximum"] > 1.0e-3:
        raise ValueError("mismatch")
    save(result, RES / (branch + "_replay87.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branch", choices=SOURCES)
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--reuse-fixed", action="store_true")
    ap.add_argument("--scratch", type=Path)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--v8", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.single:
        single(
            a.branch,
            a.assets,
            a.v8,
            a.scratch,
            a.device,
            compute=predict,
            classify=classify,
            dest=RES,
            version=87,
        )
    else:
        replay(a.branch, a.v8, a.assets, a.device, a.reuse_fixed)
