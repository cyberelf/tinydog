"""Feed the unmodified C++ ESP32 frontend with continuous signed PCM."""

import ctypes as c
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from audio4 import ROOT, loadjson
from prepare6 import index, pcm
from support import FRONT, PARTS, TRAIN, ptr


@lru_cache
def lib():
    p = Path("features_native.so").resolve()
    if not p.exists() or any(
        a.stat().st_mtime > p.stat().st_mtime
        for a in [ROOT / "tools/extract.cc", *list((ROOT / "src").glob("*.h*"))]
    ):
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(ROOT / "tools/extract.cc"),
                "-o",
                str(p),
            ],
            check=True,
        )
    L = c.CDLL(str(p))
    L.g_scores.restype = None
    return L


def compute(x, v, save_q=True):
    scale, zero = loadjson(ROOT / "models/networks.json")["accuracy"]["input"]
    r = v["right"]
    starts = np.flatnonzero(v["offsets"] == 0)
    raw = np.empty((len(r), 168), "u1")
    mel = np.empty((len(r), 224), "u1")
    q = (
        np.empty((len(r), 3136), "i1")
        if save_q
        else np.empty((int(np.diff(np.r_[starts, len(r)]).max()), 3136), "i1")
    )
    for i, j in zip(starts, np.r_[starts[1:], len(r)]):
        clip = x[r[i] - 1 : r[j - 1] + 1]
        assert len(clip) == j - i + 1
        assert (
            lib().extract(
                ptr(clip),
                len(clip),
                ptr(raw[i:j]),
                ptr(mel[i:j]),
                ptr(q[i:j] if save_q else q),
                c.c_float(scale),
                zero,
            )
            == j - i
        )
    return raw, mel, q if save_q else None


def score(x, prog, depth):
    assert x.dtype == prog.dtype == np.uint8 and prog.shape[1] == 2 * depth + (
        1 << depth
    )
    y = np.empty(len(x), "i")
    lib().g_scores(ptr(x), len(x), x.shape[1], ptr(prog), len(prog), depth, ptr(y))
    return y


def features(k, tag):
    return np.load(f"{k}.{tag}.npy", mmap_mode="r")


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:] or [*TRAIN, *PARTS]:
        raw, mel, q = compute(pcm(k), index(k), True)
        for name, z in zip((*FRONT, "int8"), [raw, mel, q]):
            np.save(k + "." + name + ".npy", z)
        print(k, len(q), "integer features", flush=True)
