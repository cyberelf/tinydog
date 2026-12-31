"""Generate high-resolution landmarks from the audio alone for duplicate screening.
Cache indices are private. No annotation, learned class score or file ID in the descriptor.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, waves
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from domain14 import sha

STORE = Path("domain14/landmarks")
PARTS = (
    "supplement",
    "valid",
    "test",
    "strong",
    "cal",
    "weak",
    "fresh",
    "room",
    "extra",
    "animal",
    "animaldev",
    "background",
    "public",
    "external",
)
SEED = 14913
BANDS = 24
LENGTH = 20
WIDTH = BANDS * LENGTH
BITS = 16 * 16
STEP = 160
WINDOW = 12800


def landmarks(w):
    # 32 ms Hann, 10 ms stride. Dynamic range is relative to the center patch.
    z = np.pad(w, (256, 256))
    frames = np.lib.stride_tricks.sliding_window_view(z, 512)[::STEP]
    spec = np.abs(rfft(frames * np.hanning(512).astype("f"), workers=1))[:, 2:242]
    pool = (spec.reshape(len(spec), BANDS, 10) ** 2).mean(2) + 1.0e-13
    log = 10 * np.log10(pool)
    level = 10 * np.log10(pool.mean(1))
    if len(level) < 65 or level.max() < -66:
        return np.empty(0, int), np.empty((0, WIDTH), "f")
    flux = np.maximum(0.0, np.diff(log, axis=0, prepend=log[:1])).mean(1)
    envelope = level + flux * 1.65
    peaks = np.flatnonzero(
        (envelope == maximum_filter1d(envelope, 19))
        & (level > max(-64, level.max() - 35))
    )
    note = np.flatnonzero(
        (level == maximum_filter1d(level, 27)) & (level > max(-64, level.max() - 34))
    )
    pick = np.unique(np.r_[peaks, note])
    sel = np.minimum(np.maximum(pick, 40), max(40, len(level) - 41))
    pick = np.unique(sel)
    i = pick[:, None] + np.arange(-40, 40)
    q = log[i.clip(0, len(log) - 1)]
    q = np.maximum(q, q.max((1, 2), keepdims=True) - 42.0)
    q = q.reshape(len(q), LENGTH, 4, BANDS).mean(2)
    q = q - 0.80 * q.mean(1, keepdims=True)
    q = q - q.mean((1, 2), keepdims=True)
    q = q.reshape(len(q), WIDTH)
    length = np.sqrt(np.einsum("ij,ij->i", q, q))
    keep = length > 12.0
    return pick[keep] * STEP, q[keep] / length[keep, None]


def make(p):
    STORE.mkdir(exist_ok=True, parents=True)
    out = STORE / (p + ".npz")
    tag = sha(CACHE / p / "manifest.json")
    if out.exists():
        with np.load(out) as f:
            if f["tag"].item() != tag:
                raise ValueError("stale recording index")
        return
    rows = []
    starts = []
    files = []
    t = time.time()
    for i, (_, wave) in enumerate(waves(p)):
        s, f = landmarks(wave)
        starts.append(s)
        files.append(np.full(len(s), i))
        rows.append(f.astype("f2"))
    x = np.vstack(rows)
    # Locality-sensitive hashing is for candidate retrieval only.
    proj = np.random.default_rng(SEED).standard_normal((WIDTH, BITS), dtype="f")
    code = []
    for a in range(0, len(x), 2048):
        b = x[a : a + 2048].astype("f") @ proj
        code.append(np.packbits(b >= 0, axis=1).copy().view("<u2"))
    np.savez(
        out,
        tag=np.asarray(tag),
        t=np.concatenate(starts).astype("i4"),
        id=np.concatenate(files).astype("i4"),
        x=x,
        code=np.vstack(code),
    )
    print(
        p,
        len(files),
        len(x),
        round(time.time() - t, 1),
        time.strftime("%T"),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*")
    a = ap.parse_args()
    for p in a.groups or PARTS:
        make(p)
