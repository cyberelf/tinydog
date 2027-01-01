"""Record-level and neighbourhood evidence derived from cross-fitted teachers."""

import numpy as np
from base55 import RECIPES
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from scipy.special import expit
from source55 import FAMILIES

LOCAL = [k for k in RECIPES if k != "scene"]


def read(p, branch, training=False):
    if training != (p in FAMILIES[branch]):
        raise ValueError("wrong prediction source")
    g, st = boundaries(p)
    use = usable(p) if training else np.ones(len(st), bool)

    def pull(k):
        x = np.load(CACHE / p / (branch + "_" + k + ".npy"))
        if x.ndim != 1:
            raise ValueError("logits")
        active = use if k == "scene" else use[g]
        if not np.array_equal(np.isfinite(x), active):
            raise ValueError("mask")
        return x[active]

    x = np.column_stack([pull(k) for k in LOCAL])
    n = np.bincount(g)[use]
    a = pull("scene")
    if n.sum() != len(x) or len(n) != len(a):
        raise ValueError("grid mismatch")
    if not training:
        return x, a, n
    y = truth(p)[use[g]]
    present = truth(p, "dog")[use]
    c = np.repeat(present, n)
    w = np.ones(len(y))
    if p == "animal":
        w *= 0.63
    if p == "extra":
        w *= np.where(c, 0.8, 0.24)
    return x, a, n, y, c, w


def assemble(parts, branch):
    return tuple(
        np.concatenate(rows)
        for rows in zip(*(read(p, branch, True) for p in parts), strict=True)
    )


def edges(x, width):
    n = np.asarray(width)
    g = np.repeat(np.arange(len(n)), n)
    st = n.cumsum() - n
    i = np.arange(len(g))

    def get(k):
        return x[(i + k).clip(st[g], st[g] + n[g] - 1)]

    return st, g, get


def build(raw, scene, n):
    x = raw.clip(-9, 9)
    st, g, get = edges(x, n)
    top = np.maximum.reduceat(x, st)[g]
    low = np.minimum.reduceat(x, st)[g]
    mean = np.add.reduceat(x, st)[g] / n[g, None]
    spread = np.sqrt(
        np.maximum(0, np.add.reduceat(x * x, st)[g] / n[g, None] - mean**2)
    )
    rate = np.add.reduceat(expit(x), st)[g] / n[g, None]
    gate = scene[g, None].clip(-9, 9)
    v = np.column_stack([x, gate])
    tilt = x - x.mean(1, keepdims=True)
    near = []
    for k in (1, 2, 4):
        a, b = get(-k), get(k)
        near.extend([np.maximum(a, b) - x, np.minimum(a, b) - x])
    # Keep the timing model invariant to reversing a recording.
    context = np.column_stack([top - x, x - low, x - mean, mean, spread, rate])
    fields = np.column_stack([x.std(1), x.min(1), x.max(1), x.mean(1), tilt])
    shape = np.column_stack([v, *near, context, fields])
    return {"scores": v, "local": np.column_stack([v, *near]), "shape": shape}


def prove():
    rng = np.random.default_rng(55)
    n = np.array([1, 2, 18, 19, 3, 11])
    x = rng.normal(size=(n.sum(), len(LOCAL)))
    a = rng.normal(size=len(n))
    for k, h in build(x, a, n).items():
        reverse = build(x[::-1], a[::-1], n[::-1])[k][::-1]
        np.testing.assert_allclose(h, reverse, atol=1e-6)
        parts = np.split(x, n.cumsum()[:-1])
        single = np.vstack(
            [build(v, a[j : j + 1], n[j : j + 1])[k] for j, v in enumerate(parts)]
        )
        np.testing.assert_allclose(h, single, atol=1e-6)
        print(k, h.shape, flush=True)


if __name__ == "__main__":
    prove()
