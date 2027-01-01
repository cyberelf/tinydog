"""Shared half-second cells; edge templates point into the target from either side."""

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from cache11 import CACHE
from coarse21 import layout
from data17 import make_features
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
TIMES = (np.arange(-25, 25, dtype="f") + 0.5) * 0.02
OFFSETS = np.arange(-0.34, 0.341, 0.02, dtype="f")


@lru_cache(None)
def kernels():
    t = TIMES[None, :] - OFFSETS[:, None]
    # Relative to a window edge: a dying sound runs from outside to inside,
    # and a short transient can be centred on either side of that edge.
    bank = [
        expit(-t / 0.064),
        np.exp(-0.5 * (t / 0.090) ** 2),
        np.exp(-0.5 * (t / 0.210) ** 2),
    ]
    u = np.stack(bank)
    u -= u.mean(-1, keepdims=True)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return u.reshape(-1, len(TIMES)).T


def tracks(x, eff):
    a = x[:, :252]
    tags = np.stack([a[:, i : i + 20] for i in [0, 20, 40, 80, 120]] + [eff[:, :20]])
    avg = tags.mean(0)
    dog = tags[:, :, :8].max(2)
    cp = a[:, 160:169]
    mob = 0.5 * (a[:, 169:188] + a[:, 207:226])
    q = np.column_stack(
        [
            dog.mean(0),
            cp[:, ::3].mean(1),
            avg[:, 1:4].max(1),
            avg[:, 4:8].max(1),
            dog.std(0),
            cp[:, 1::3].mean(1),
            cp[:, 2::3].mean(1),
            avg[:, 10:12].max(1),
            avg[:, 12],
            mob[:, 2:9].max(1),
            avg[:, :8].max(1) - avg[:, 10:12].max(1),
        ]
    )
    fine = x[:, 252:364].reshape(-1, 2, 28)
    energy = fine.mean(1)
    return np.column_stack(
        [q.repeat(2, 0), energy[:, [0, 1, 6, 8]], energy[:, 16::3].max(1)]
    )


def describe(t):
    inner = t[:, 25:]
    outer = t[:, :25]
    inside = inner.max(1)
    outside = outer.max(1)
    short = np.column_stack(
        [
            inside,
            inside - outside,
            inner.mean(1),
            inner[:, :4].mean(1),
            inner[:, :6].mean(1) - outer[:, -6:].mean(1),
        ]
    )
    # Same delays are applied to dog logits, energy, flux and periodicity.
    src = t[:, :, [0, 1, 2, 3, 11, 14, 15]].transpose(0, 2, 1)
    z = src - src.mean(2, keepdims=True)
    corr = (z @ kernels()).reshape(len(t), src.shape[1], 3, -1)
    norm = np.maximum(0.10, np.linalg.norm(z, axis=-1))
    opt = OFFSETS[corr.argmax(-1)]
    high = corr.max(-1) / norm[:, :, None]
    gap = (corr[:, :, :, 18:].max(-1) - corr[:, :, :, :17].max(-1)) / norm[:, :, None]
    return np.column_stack(
        [
            short,
            opt.reshape(len(t), -1),
            high.reshape(len(t), -1),
            gap.reshape(len(t), -1),
        ]
    )


def build(p):
    g, start, lo, hi = layout(p, 2)
    x = make_features(p)
    eff = np.load(CACHE / p / "eff18.npy", mmap_mode="r")
    if len(eff) != len(x):
        raise ValueError("length")
    for a in range(0, len(g), 256):
        s = slice(a, a + 256)
        rows = np.clip(
            start[s, None] + np.arange(-25, 75), lo[s, None], hi[s, None] - 1
        )
        l, r = rows.min() // 2, rows.max() // 2 + 1
        z = tracks(x[l:r].astype("f"), eff[l:r].astype("f"))
        b = z[rows - 2 * l]
        yield np.stack([describe(b[:, :50]), describe(b[:, 50:][:, ::-1])], 1).astype(
            "f2"
        )


def features(p):
    dest = CACHE / p / "edge57.npy"
    if not dest.exists():
        temp = dest.with_suffix(".part.npy")
        x = np.concatenate(list(build(p)))
        assert np.isfinite(x).all()
        np.save(temp, x)
        temp.replace(dest)
    x = np.load(dest, mmap_mode="r")
    if x.shape != (len(layout(p, 2)[0]), 2, 143):
        raise ValueError(x.shape)
    return x


def proof():
    v = np.stack([expit(-(TIMES - k) / 0.064) for k in [-0.22, 0.0, 0.32]]).astype("f")
    a = describe(v[:, :, None].repeat(16, 2))
    np.testing.assert_allclose(a[:, 80], [-0.22, 0, 0.32], atol=0.001)
    assert np.isfinite(describe(np.ones((1, 50, 16), "f"))).all()
    print("falling edges, seconds", a[:, 80], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    proof()
    for p in ap.parse_args().parts:
        x = features(p)
        print(p, x.shape, time.strftime("%T"), flush=True)
