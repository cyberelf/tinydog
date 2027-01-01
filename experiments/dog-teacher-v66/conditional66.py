"""Estimate how many mistakes moving one recording's cutoff will repair or introduce."""

from pathlib import Path

import numpy as np
from cache11 import CACHE
from fit12 import boundaries
from gate60 import load as previous
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
MOVES = np.array(
    [0.0, -0.2, 0.2, -0.45, 0.45, -0.8, 0.8, -1.25, 1.25, -2.0, 2.0, -3.0, 3.0]
)
NAMES = [
    "anchor",
    "score",
    "rank",
    "source",
    "joint",
    "careful",
    "soft",
    "rescue",
    "remove",
    "stronger",
    "looser",
    "weak_negs",
]


def load(p):
    g, st = boundaries(p)
    prefix = "b" if p == "valid" else "w"
    src = "v61" if p == "valid" else "h61"

    def stack(keys, m):
        x = np.stack([np.load(CACHE / p / (k + ".npy")) for k in keys], 1).astype("d")
        if len(x) != m or not np.isfinite(x).all():
            raise ValueError("prediction")
        return x.clip(-8.0, 8.0)

    identity = stack(
        [src + "_" + k for k in ("tree", "dense", "labels", "broad", "partners")],
        len(st),
    )
    species = stack(["species62_" + k for k in ("equal", "reliable", "patch")], len(st))
    rank = stack(
        [prefix + "65_" + k for k in ("mean", "plain", "cold", "prior", "average")]
        + [prefix + "63_" + k for k in ("edge", "gap", "heavy", "adjacent")],
        len(g),
    )
    old, n = previous(p)
    voices = np.column_stack([a.mean(1) for a in old.values()])
    return dict(rank=rank, source=identity[g], species=species[g], voices=voices), n


def design(x, n, z):
    st = n.cumsum() - n
    z = np.nan_to_num(z, nan=0.0).clip(-15.0, 15.0)
    base = z >= 0.0
    change = (z[:, None] + MOVES >= 0.0) != base[:, None]
    count = np.add.reduceat(change, st, axis=0)

    def avg(h):
        return np.add.reduceat(h, st, axis=0) / n[:, None]

    def group(h):
        return np.broadcast_to(h[:, None, :], (len(n), len(MOVES), h.shape[1]))

    def where(h):
        return (
            np.add.reduceat(change[:, :, None] * h[:, None, :], st, axis=0)
            / count.clip(1.0)[:, :, None]
        )

    p = expit(z)
    top = np.maximum.reduceat(z, st)
    margin = np.minimum.reduceat(abs(z), st)
    b = np.add.reduceat(base, st)
    q = avg(np.column_stack([z, p, 4.0 * p * (1 - p), base]))
    info = np.column_stack([q, top / 4, margin / 3, b > 0, b == n])
    fixed = np.stack(
        [np.broadcast_to(abs(MOVES), count.shape), np.sqrt(count), count / n[:, None]],
        -1,
    )
    c = np.column_stack([p, z / 2, p * (1.0 - p) * 4, np.abs(2 * p - 1)])
    basic = np.concatenate([fixed, where(c), group(info).clip(-3.0, 3.0)], -1)

    def extra(d):
        t = expit(d)
        u = t.mean(1)
        stat = np.column_stack(
            [u, t.std(1), np.mean(d, 1) / 4.0, u - p, np.min(t, 1), np.max(t, 1)]
        )
        return np.concatenate(
            [
                where(stat),
                group(avg(stat)),
                group(np.maximum.reduceat(stat[:, :2], st, axis=0)),
            ],
            -1,
        )

    rank = np.concatenate([extra(x["rank"]), extra(x["voices"])], -1)
    source = group(np.column_stack([x["source"][st] / 4.0, x["species"][st] / 3.0]))
    out = {}
    for k, d in [
        ("score", [basic]),
        ("rank", [basic, rank]),
        ("source", [basic, source]),
        ("joint", [basic, rank, source]),
    ]:
        v = np.concatenate(d, -1)
        v = np.concatenate([np.ones((*count.shape, 1)), v / np.sqrt(v.shape[-1])], -1)
        out[k] = v
    return st, change, count, out


def adjustments(x, n, z, tr, te, y, weight, weak):
    st, change, count, bank = design(x, n, z)
    if np.any(tr & te):
        raise ValueError("mixed sets")
    for a in [tr, te, weak]:
        if not np.array_equal(np.repeat(a[st], n), a):
            raise ValueError("incomplete")
    # Estimate the expected gain *per changed window*. A move can recover
    # positives or remove negatives. Losses never include an outer label.
    old = z >= 0
    prior = 1.0 - 2.0 * expit(abs(np.nan_to_num(z, nan=0.0)))
    mass = count.clip(1)
    null = np.add.reduceat(prior[:, None] * change, st, axis=0) / mass
    wt = np.add.reduceat(weight[:, None] * change, st, axis=0)

    def fit(field, ridge, add=False):
        extrapolate = tr.copy()
        if not add:
            extrapolate &= ~weak
        target = np.zeros(len(y))
        target[extrapolate] = 2.0 * (y[extrapolate] != old[extrapolate]) - 1.0
        total = np.add.reduceat(target[:, None] * change, st, axis=0) / mass
        out = null.copy()
        for direction in [-1.0, 1.0]:
            feat = bank[field]
            ok = (np.sign(MOVES) == direction) & (count > 0)
            use = ok & extrapolate[st, None] & (wt > 0)
            # Repeated thresholds affecting the same record share its weight.
            q = np.maximum(1, use.sum(1))
            w = wt[use] / np.broadcast_to(q[:, None], wt.shape)[use]
            a = feat[use]
            b = (total - null)[use]
            solve = np.linalg.solve(
                a.T @ (w[:, None] * a) + ridge * np.eye(a.shape[1]), a.T @ (w * b)
            )
            out[ok] += feat[ok] @ solve
        return count * np.clip(out, -1.0, 1.0)

    def decision(gain, penalty=0.03, side=0, soft=False):
        reward = gain - penalty * count - 0.02 * abs(MOVES)
        if side:
            reward[:, np.sign(MOVES) == -side] = -np.inf
        if soft:
            reward[:, 1:] = np.where(count[:, 1:] > 0, reward[:, 1:], -np.inf)
            reward[:, 1:] -= 0.24
            a = np.exp((reward - reward.max(1, keepdims=True)) / 0.12)
            return (a @ MOVES) / a.sum(1)
        return MOVES[np.argmax(reward, axis=1)]

    output = [np.zeros(len(n))]
    for field in ["score", "rank", "source", "joint"]:
        u = fit(field, 4.0)
        output.append(decision(u))
    output.extend(
        [
            decision(u, 0.15),
            decision(u, soft=True),
            decision(u, side=1),
            decision(u, side=-1),
            decision(fit("joint", 14.0)),
            decision(fit("joint", 1.0)),
            decision(fit("joint", 4.0, True)),
        ]
    )
    assert len(output) == len(NAMES)
    return np.repeat(np.stack(output), n, axis=1)[:, te]


def proof():
    rng = np.random.default_rng(6601)
    n = rng.integers(1, 20, 36)
    z = rng.normal(size=n.sum())
    y = rng.random(len(z)) < expit(z)
    w = np.repeat(np.arange(len(n)) % 4 == 2, n)
    g = np.repeat(np.arange(len(n)) % 5 == 0, n)
    a = {
        k: rng.normal(size=(n.sum(), 5))
        for k in ("rank", "voices", "source", "species")
    }
    for k in ["species", "source"]:
        a[k] = np.repeat(a[k][: len(n)], n, axis=0)
    target = np.where(w, False, y)
    weights = np.where(w, 0.2, 1.0)
    q = adjustments(a, n, z, ~g, g, target, weights, w)
    target[g] = ~target[g]
    np.testing.assert_array_equal(q, adjustments(a, n, z, ~g, g, target, weights, w))
    r = adjustments(
        {k: v[::-1] for k, v in a.items()},
        n[::-1],
        z[::-1],
        ~g[::-1],
        g[::-1],
        target[::-1],
        weights[::-1],
        w[::-1],
    )
    np.testing.assert_allclose(q, r[:, ::-1], atol=1e-6)
    print("test labels masked, reversal checked")


if __name__ == "__main__":
    proof()
