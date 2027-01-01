"""Cross-check a possible bark with disjoint sounds from this recording only."""

import argparse
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from grid55 import read
from halfgrid import counts
from retrieve40 import features
from scipy.special import expit, softmax
from source55 import FAMILIES

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
VIEWS = ["shape", "encoder", "perch", "speech", "yam", "tags", "stem"]


def gram(x):
    y = x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-5)
    return y @ y.transpose(0, 2, 1)


def supports(sim, z, d):
    score = z[:, None, :]
    far = np.abs(np.arange(z.shape[1])[:, None] - np.arange(z.shape[1])) >= d
    valid = far.any(1)
    # Only the candidate window lends its label estimate. The query and all
    # its intersecting neighbours have exactly zero borrowing weight.
    x = np.where(far, sim, -1e4)
    prob = expit(score)
    pos = (score > 1.0) & far
    neg = (score < -1.0) & far
    nearpos = np.where(pos, sim, -1.0).max(-1)
    nearneg = np.where(neg, sim, -1.0).max(-1)
    mx = x.max(2)
    w = softmax(10 * x, axis=-1) * far
    vote = (w * prob).sum(2)
    alt = (w * score).sum(2)
    count = (w * w).sum(2)
    posmass = (far * prob).sum(2)
    negmass = (far * (1 - prob)).sum(2)
    avgpos = (sim * prob * far).sum(2) / posmass.clip(0.1)
    avgneg = (sim * (1 - prob) * far).sum(2) / negmass.clip(0.1)
    spread = np.sqrt((w * (score - alt[:, :, None]) ** 2).sum(2))
    sel = np.stack(
        [
            mx,
            nearpos,
            nearneg,
            nearpos - nearneg,
            avgpos,
            avgneg,
            avgpos - avgneg,
            vote,
            alt,
            count,
            spread,
        ],
        axis=-1,
    )
    sel[:, ~valid] = 0.0
    return sel


def pair(x, z):
    if x.ndim != 3 or x.shape[1] != z.shape[1] + 1:
        raise ValueError("half count")
    # Centering is within this recording and uses unlabeled vectors only.
    raw = gram(x)
    v = gram(x - x.mean(1, keepdims=True))
    like = 0.35 * raw + 0.65 * v
    matched = 0.5 * (like[:, :-1, :-1] + like[:, 1:, 1:])
    best = np.maximum.reduce(
        [like[:, :-1, :-1], like[:, 1:, 1:], like[:, :-1, 1:], like[:, 1:, :-1]]
    )
    aligned = supports(matched, z, 2)
    isolated = supports(best, z, 3)
    return np.concatenate([aligned, isolated], 2)


def build(p, b, k):
    train = p in FAMILIES[b]
    raw, scene, n, *_other = read(p, b, train)
    use = usable(p) if train else np.ones(len(n), bool)
    length = counts(index(p)["files"])
    if not np.array_equal(length[use] - 1, n):
        raise ValueError("selection")
    z = raw.clip(-8, 8).mean(1).astype("f")
    arr = features(p, k)
    if arr.shape[0] != length.sum():
        raise ValueError("missing cells")
    outside = (length.cumsum() - length)[use]
    st = n.cumsum() - n
    vals = np.empty((len(z), 22), "f")
    for l in np.unique(n):
        f = np.flatnonzero(n == l)
        for j in range(0, len(f), 48):
            fi = f[j : j + 48]
            i = st[fi, None] + np.arange(l)
            h = outside[fi, None] + np.arange(l + 1)
            vals[i] = pair(arr[h].astype("f"), z[i])
    if not np.isfinite(vals).all():
        raise ValueError("nonfinite support")
    return vals


def work(p, b):
    return CACHE / p / (b + "_within59.npy")


def write(p, b):
    dest = work(p, b)
    cols = []
    for k in VIEWS:
        a = build(p, b, k)
        cols.append(a)
        print(p, k, a.shape, flush=True)
    temp = dest.with_suffix(".part.npy")
    np.save(temp, np.column_stack(cols))
    temp.rename(dest)


def proof():
    rng = np.random.default_rng(5901)
    for l in (1, 2, 3, 7, 19, 23, 62):
        x = rng.normal(size=(5, l + 1, 31))
        z = rng.normal(size=(5, l))
        base = pair(x, z)
        assert np.isfinite(base).all()
        np.testing.assert_allclose(
            pair(x[:, ::-1], z[:, ::-1])[:, ::-1], base, atol=1e-9
        )
        np.testing.assert_allclose(pair(x[:1], z[:1]), base[:1], atol=1e-9)
        for j in range(l):
            u = z.copy()
            u[:, max(j - 1, 0) : j + 2] += 9.0
            np.testing.assert_allclose(pair(x, u)[:, j], base[:, j], atol=1e-9)
    print("non-overlap of scores, time reversal, scope passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "parts",
        nargs="*",
        choices=["valid", "strong", "cal", "room", "weak", "animal", "extra"],
    )
    ap.add_argument("--proof", action="store_true")
    args = ap.parse_args()
    if args.proof:
        proof()
    for p in args.parts:
        write(p, "b55" if p in ("strong", "valid") else "w55")
