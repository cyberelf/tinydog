"""Replay continuous audio directly through the generated detector."""

import ctypes as c
from pathlib import Path

import numpy as np
from checks import probes
from compile_gp import build_host
from dsp import ptr
from prep import SR, anno, coverage


def library(src, tag):
    so = Path(tag + ".so").resolve()
    build_host(src, so)
    lib = c.CDLL(str(so))
    lib.score_file.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p]
    return lib


def stream(lib, x, idx):
    r = idx["right"]
    starts = np.flatnonzero(idx["offsets"] == 0)
    out = np.empty(len(r), dtype="i")
    decisions = np.empty(len(r), dtype="u1")
    for i, j in zip(starts, np.r_[starts[1:], len(r)]):
        raw = x[r[i] - 1 : r[j - 1] + 1]
        assert len(raw) == j - i + 1
        assert (
            lib.score_file(ptr(raw), len(raw), ptr(out[i:j]), ptr(decisions[i:j]))
            == j - i
        )
    return out, decisions


def cal_labels(idx):
    ev = anno("cal")
    return np.array(
        [coverage(ev[p], t / SR)[0] > 0 for p, t in zip(idx["paths"], idx["offsets"])]
    )


def probe_idx():
    n = len(probes())
    return {
        "right": np.arange(1, n * 2, 2, dtype="i"),
        "offsets": np.zeros(n, dtype="i"),
    }
