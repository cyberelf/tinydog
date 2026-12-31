"""Offline raw signal and integer expression evaluator."""

import ctypes as c
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from audio4 import ROOT
from groups import TRAIN
from prepare6 import pcm


@lru_cache
def lib():
    path = Path("waves.so").resolve()
    src = ROOT / "tools/features.c"
    if not path.exists() or any(
        q.stat().st_mtime > path.stat().st_mtime
        for q in (src, *list((ROOT / "src").glob("*.h")))
    ):
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-std=c99",
                "-O3",
                "-fPIC",
                "-shared",
                src,
                "-o",
                path,
            ],
            check=True,
        )
    L = c.CDLL(str(path))
    for key in [
        "extract",
        "formulas",
        "predict",
        "pool_all",
        "summarize_all",
        "spectrum",
        "neighbours",
    ]:
        getattr(L, key).restype = None
    return L


def ptr(a):
    assert a.flags.c_contiguous
    return c.c_void_p(a.ctypes.data)


def raw(x, spec=False):
    assert x.shape[1] == 8000 and x.dtype == np.int16
    f = np.empty((len(x), 25, 80), dtype="u1")
    (lib().spectrum if spec else lib().extract)(ptr(x), len(x), ptr(f))
    return f


def waves(key, spec=False):
    path = Path(f"fft_{key}.npy" if spec else f"gp_{key}.npy")
    if not path.is_file():
        if key in ("test", "fresh"):
            assert (ROOT / "selection.json").exists()
        x = raw(pcm(key), spec)
        with open(path.with_suffix(".temp"), "wb") as f:
            np.save(f, x)
        path.with_suffix(".temp").replace(path)
        print("features", key, x.shape, flush=True)
    return np.load(path, mmap_mode="r")


def expressions(x, expr):
    assert x.dtype == np.uint8 and x.ndim == 2
    for t in expr:
        h = 0
        for j in t:
            assert 0 <= j <= 520 and (j >= 256 or j < x.shape[1])
            h += 1 if j < 512 else -1
            assert 1 <= h < 64
        assert h == 1
    out = np.empty((len(x), len(expr)), dtype="u1")
    if len(expr):
        code = np.array([k for t in expr for k in [*t, -1]], dtype="i2")
        lib().formulas(ptr(x), len(x), x.shape[1], ptr(code), len(expr), ptr(out))
    return out


def predict(x, rules, d):
    assert (
        rules.shape[1] == 2 * d + (1 << d)
        and x.dtype == np.uint8
        and rules.dtype == np.uint8
    )
    z = np.empty(len(x), dtype=np.int32)
    lib().predict(ptr(x), x.shape[1], ptr(rules), len(rules), d, len(x), ptr(z))
    return z


if __name__ == "__main__":
    for k in sys.argv[1:] or [*TRAIN, "valid", "cal"]:
        waves(k)


def neighbours(f):
    assert len(f) % 25 == 0 and f.dtype == np.uint8
    out = np.empty((len(f), 3 * f.shape[1]), dtype="u1")
    lib().neighbours(ptr(f), len(f), f.shape[1], ptr(out))
    return out
