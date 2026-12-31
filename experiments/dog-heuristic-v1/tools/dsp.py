"""Build and call exactly the deployment feature code."""

import ctypes as c
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from audio4 import ROOT
from prepare6 import index, pcm


@lru_cache
def bridge(spectral):
    file = Path("lib" + str(int(spectral)) + ".so").resolve()
    sources = [ROOT / "tools/bridge.c", *sorted((ROOT / "src").glob("*.h"))]
    if not file.exists() or any(
        f.stat().st_mtime > file.stat().st_mtime for f in sources
    ):
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c99",
                "-O3",
                "-fPIC",
                "-shared",
                "-DSPECTRAL=" + str(int(spectral == 1)),
                "-DNANO=" + str(int(spectral == 2)),
                sources[0],
                "-o",
                file,
            ],
            check=True,
        )
    lib = c.CDLL(str(file))
    for key in ["extract", "augment", "windows", "reduce_scores", "predict"]:
        getattr(lib, key).restype = None
    return lib


def ptr(a):
    assert a.flags.c_contiguous
    return c.c_void_p(a.ctypes.data)


def frames(key, spec):
    return np.load(f"{key}_s{int(spec)}.npy", mmap_mode="r")


def extract(key, spec):
    path = Path(f"{key}_s{int(spec)}.npy")
    if path.exists():
        return
    x = pcm(key)
    out = np.empty((len(x), 25, (16, 80, 8)[spec]), dtype=np.uint8)
    bridge(spec).extract(ptr(x), ptr(out), len(x))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, out)
    temp.replace(path)
    print("features", key, spec, len(out), time.strftime("%T"), flush=True)


def expand(f, spec):
    if not spec:
        return f.reshape(-1, 16)
    out = np.empty((len(f) * 25, 240), dtype="u1")
    bridge(spec).augment(ptr(f), ptr(out), len(out))
    return out


def pooled(f, right, spec):
    assert right.dtype == np.int32 and right.min() >= 1 and right.max() < len(f)
    out = np.zeros((len(right), (64, 256, 32)[spec]), dtype="u1")
    bridge(spec).windows(ptr(f), ptr(right), ptr(out), len(right))
    return out


def attach(out, scores, right):
    assert scores.dtype == np.uint8
    assert len(scores) == (1 + right[-1]) * 25
    bridge(True).reduce_scores(ptr(scores), ptr(right), ptr(out), len(out))


def predict(x, rules, d):
    assert (
        rules.shape[1] == 2 * d + (1 << d)
        and x.dtype == np.uint8
        and rules.dtype == np.uint8
    )
    z = np.empty(len(x), dtype=np.int32)
    bridge(False).predict(ptr(x), x.shape[1], ptr(rules), len(rules), d, len(x), ptr(z))
    return z


if __name__ == "__main__":
    for key in sys.argv[1:]:
        assert key in ("train", "valid", "room", "extra", "cats", "mix")
        assert len(index(key)["paths"]) > 0
        for s in (0, 1, 2):
            extract(key, s)
