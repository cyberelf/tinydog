"""Generate small quantized additive rule programs, scored in integer arithmetic."""

import ctypes as c
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from audio4 import ROOT
from support import ptr


def grow(x, y, w, depth, nt, seed, lr=0.16, batch=14000, try_n=36, reg=2.0):
    assert 1 <= depth <= 6 and x.shape[1] <= 256
    x = np.ascontiguousarray(x, dtype="u1")
    y = np.ascontiguousarray(y, dtype="u1")
    w = np.ascontiguousarray(w, dtype="f")
    assert len(x) == len(y) == len(w) and y.max() == 1 and w.min() > 0
    src = ROOT / "tools/grow.cpp"
    so = Path("libgrow.so").resolve()
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
    fn = c.CDLL(str(so)).grow
    fn.restype = None
    out = np.zeros((nt, 2 * depth + (1 << depth)), dtype="u1")
    t = time.time()
    fn(
        ptr(x),
        ptr(y),
        ptr(w),
        len(x),
        x.shape[1],
        depth,
        nt,
        batch,
        min(x.shape[1], try_n),
        c.c_float(lr),
        c.c_float(reg),
        seed,
        ptr(out),
    )
    print(
        "rules",
        x.shape,
        "depth",
        depth,
        "count",
        nt,
        "seed",
        seed,
        "sec",
        round(time.time() - t, 2),
        flush=True,
    )
    return out
