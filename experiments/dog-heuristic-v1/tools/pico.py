"""Evolve one short piece of arithmetic, without any trained decision table."""

import ctypes as c
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from audio4 import ROOT, dump
from dsp import bridge, frames, ptr
from evolve import rank_score
from samples import part


@lru_cache
def arithmetic():
    src = ROOT / "tools/arithmetic.c"
    so = Path("arith.so").resolve()
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-std=c99",
            "-O3",
            "-fPIC",
            "-shared",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    fn = c.CDLL(str(so)).rate
    fn.restype = None
    return fn


def paired(f, r):
    return f[np.stack((r - 1, r), 1)]


def rate(x, gene):
    a = np.array(gene[:11], dtype="i1")
    b = np.array(gene[11:], dtype="u1")
    z = np.empty(len(x), dtype="i")
    assert x.shape == (len(z), 2, 25, 8) and x.dtype == np.uint8 and len(b) == 8
    arithmetic()(ptr(x), ptr(a), ptr(b), len(z), ptr(z))
    return z


def search(seed, times=110, peak=False):
    rng = np.random.default_rng(seed)
    mats = []
    ys = []
    for name in ["train", "room"]:
        v = part(name)
        ix = v["dev"]
        mats.append(paired(frames(name, 2), v["right"][ix]))
        ys.append(v["y"][ix])
    from select6 import probes

    raw = probes()
    f = np.empty((2 * len(raw), 25, 8), dtype="u1")
    bridge(2).extract(ptr(raw), ptr(f), len(f))
    x = np.vstack([*mats, paired(f, np.arange(1, len(f), 2))])
    b = len(x) - len(raw)
    a = len(ys[0])

    def fitness(gene):
        s = rate(x, gene)
        # Reject triggers on a silent microphone and avoid constant tones, clicks and noise.
        cutoff = np.partition(s[:a], a // 3)[a // 3]
        return (
            0.75 * rank_score(s[:a], ys[0])
            + 0.25 * rank_score(s[a:b], ys[1])
            - 0.08 * (s[b:] >= cutoff).sum()
        )

    def draw():
        return np.r_[
            rng.integers(-14, 15, 8), rng.integers(-5, 6, 3), rng.integers(0, 195, 8)
        ]

    best = {}
    trace = []
    for it in range(times + 1):
        candidates = list(best)
        for j in range(28):
            if not candidates or j == 0:
                g = draw()
            else:
                g = np.array(candidates[int(rng.random() ** 2 * len(candidates))])
                if rng.random() < 0.18:
                    h = candidates[rng.integers(len(candidates))]
                    g = np.where(rng.random(19) < 0.25, h, g)
                for _ in range(1 + int(rng.random() ** 3 * 6)):
                    k = rng.integers(19)
                    g[k] += round(
                        rng.normal()
                        * (
                            rng.choice([4, 15, 46])
                            if k >= 11
                            else rng.choice([1, 4, 10])
                        )
                    )
                g[:11] = g[:11].clip(-31, 31)
                g[11:] = g[11:].clip(0, 240)
            if peak:
                g[8:11] = [1, 0, 0]
            key = tuple(g.tolist())
            if key not in best:
                best[key] = fitness(g)
        best = dict(sorted(best.items(), key=lambda x: -x[1])[:12])
        trace.append(next(iter(best.values())))
        if it % 25 == 0:
            print("arithmetic", seed, it, trace[-1], flush=True)
    return {"gene": next(iter(best)), "fitness": trace, "seed": seed}


if __name__ == "__main__":
    import sys

    peak = "--peak" in sys.argv
    dump(
        Path("peak.json" if peak else "arithmetic.json"),
        [search(s, peak=peak) for s in (323, 543, 952, 1037, 342, 7783, 2934, 53)],
    )
