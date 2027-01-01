"""Extract label-free timing, scene, repetition and nearby activity cues."""

from pathlib import Path

import numpy as np
from aggregate14 import FILE
from data86 import TIME
from factor13 import collect
from fit12 import boundaries
from lock72 import TAG
from scipy.special import expit
from tables11 import compressed
from tempo12 import inputs
from time95 import align

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local99")


def layout(g):
    n = np.bincount(g)
    s = n.cumsum() - n
    if not np.array_equal(np.repeat(np.arange(len(n)), n), g):
        raise ValueError("layout")
    return n, s


def acoustic(p):
    # All expert predictions are pre-calibration values, fitted on training recordings.
    g, _ = boundaries(p)
    coarse = collect(p, TIME + ["w12_aux", "w12_event", "w12_near"])
    scene = collect(p, FILE)
    t = inputs(p, ["tags"])[0].astype("f")
    # Separate the expert families so one source does not dominate.
    cp = t[:, 160:169].reshape(-1, 3, 3)
    h = np.stack([t[:, j : j + 20] for j in (0, 20, 40, 80, 120)])
    broad = compressed(h.mean(0))
    frame = np.column_stack(
        [broad, cp.mean(1), cp[:, :, 0].std(1), t[:, 249:251]]
    ).clip(-14, 14)
    idx, w = align(p)
    v = frame[idx]
    if v.shape[0] != len(g):
        raise ValueError("mapping")
    cs = []
    for a, b in [(0, 26), (0, 6), (6, 19), (19, 26)]:
        z, u = v[:, a:b], w[:, a:b]
        good = u.sum(1)
        # Shorter clips use whole-window values for an unobserved side.
        if (good == 0).any():
            valid = good > 0
            peak = np.where(u[:, :, None] > 0, z, -np.inf).max(1)
            avg = np.einsum("ijk,ij->ik", z, u) / good.clip(1.0e-6)[:, None]
            peak[~valid], avg[~valid] = cs[0][~valid], cs[1][~valid]
        else:
            peak = np.where(u[:, :, None] > 0, z, -np.inf).max(1)
            avg = np.einsum("ijk,ij->ik", z, u) / good[:, None]
        cs.extend([peak, avg])
    return descriptors(g, coarse, scene, np.column_stack(cs))


def descriptors(g, coarse, scene, sub):
    n, s = layout(g)
    rows = np.arange(len(g))

    def at(x, t):
        return x[np.clip(rows + t, s[g], s[g] + n[g] - 1)]

    def maxfile(x):
        return np.maximum.reduceat(x, s, axis=0)

    def avgfile(x):
        return np.add.reduceat(x, s, axis=0) / n[:, None]

    vote = coarse[:, :6]
    z = vote.mean(1)
    pairs = []
    for d in [1, 2, 3]:
        a, b = at(z, -d), at(z, d)
        pairs.extend(
            [a, b, np.minimum(a, b), np.maximum(a, b), abs(a - b), z - (a + b) / 2]
        )
    peak = maxfile(z)
    density = np.column_stack([np.add.reduceat(expit(z + b), s) for b in (-2, 0, 2)])
    loc = np.column_stack(
        [coarse, z, vote.std(1), np.min(vote, 1), np.max(vote, 1), pairs[2], pairs[3]]
    )
    run = np.column_stack(
        [
            loc,
            *pairs,
            z - peak[g],
            np.maximum(0, z),
            np.abs(z),
            peak[g],
            maxfile(coarse)[g],
            avgfile(coarse)[g],
            density[g],
            (rows == s[g]),
            (rows == s[g] + n[g] - 1),
        ]
    )
    file = np.column_stack(
        [
            scene,
            maxfile(coarse),
            avgfile(coarse),
            density,
            peak,
            maxfile(sub[:, :10]),
            avgfile(sub[:, :10]),
        ]
    )
    weak = np.column_stack([run, scene[g], sub])
    # Mean versus peak for the early, middle, and late regions of the same signal.
    sides = sub[:, 26:].reshape(len(g), 3, 2, 13)
    local = np.column_stack(
        [run, sub[:, :26], (sides[:, :, 0] - sides[:, :, 1]).reshape(len(g), -1)]
    )
    out = dict(near=loc, sequence=run, acoustic=local, all=weak, scene=file)
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ValueError("values")
    return out


def run():
    TMP.mkdir(exist_ok=True)
    for p in (TAG, "cal", "weak"):
        features = acoustic(p)
        np.savez(TMP / (p + ".npz"), **features)
        print(p, {k: v.shape for k, v in features.items()}, flush=True)


if __name__ == "__main__":
    run()
