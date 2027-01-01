"""Feature views used by the fine-grained language-audio experiments."""

import argparse

import numpy as np
from clean14 import usable
from clock32 import mapping
from encode58 import read
from fit12 import boundaries
from learn13 import truth
from learning import save
from model58 import RES, TERMS, UNIQUE
from sklearn.metrics import average_precision_score


def grid():
    # A 25ms spectral window starts every 10ms. A token represents 16 frame
    # centres, so each nominal temporal cell starts 7.5ms after its first hop.
    t = 0.0075 + np.arange(65) * 0.16
    t[0] = 0.0
    a = np.arange(19)[:, None] * 0.5
    w = np.maximum(0, np.minimum(a + 1, t[None, 1:]) - np.maximum(a, t[None, :-1]))
    if not np.allclose(w.sum(1), 1) or w[:, -1].any():
        raise ValueError("alignment")
    return w.astype("f")


def average(x, owner):
    w = grid()
    out = np.empty((len(x), 19, x.shape[-1]), "f")
    for i in range(0, len(x), 64):
        out[i : i + 64] = w @ x[i : i + 64].astype("f")
    return out[owner]


def maxima(x, owner):
    return np.stack([x[:, w > 0.001].max(axis=1) for w in grid()], 1)[owner].astype("f")


def categories(x):
    n = len(TERMS)
    t = x.reshape(*x.shape[:-1], 2, n).mean(-2)
    groups = [
        [0, 1, 8, 9, 11],
        [2, 10, 17],
        [3, 13, 14, 16],
        [4, 5, 12, 15],
        [6, 20, 21, 33, 35],
        [7, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],
    ]
    a = np.stack([t[..., j].max(-1) for j in groups], -1)
    dog = a[..., :4].max(-1)
    return np.concatenate(
        [
            a,
            dog[..., None],
            (dog - a[..., 4:].max(-1))[..., None],
            dog[..., None] - a[..., 4:],
        ],
        -1,
    )


def query(a, owner):
    f = a["cell"]
    scene = a["scene"].astype("f")[np.nonzero(owner)[0]]
    return average(f, owner), maxima(f, owner), scene


def engineered(a, owner):
    x, y, h = query(a, owner)
    c = categories(a["cell"].astype("f"))
    avg = average(c, owner)
    best = maxima(c, owner)
    margin = maxima(c - np.max(c[:, :63], axis=1, keepdims=True), owner)
    return np.column_stack(
        [
            x[:, UNIQUE],
            y[:, UNIQUE],
            h[:, UNIQUE],
            avg,
            best,
            margin,
            categories(h),
            categories(y - h),
        ]
    )


def features(p, k):
    owner = mapping(p).owner[:, ::2]
    a = read(p)
    if k == "direct":
        z = np.column_stack([z[:, UNIQUE] for z in query(a, owner)])
    elif k == "semantic":
        z = engineered(a, owner)
    elif k in ("raw", "local"):
        z = average(a[k], owner)
    elif k == "full":
        z = np.column_stack([engineered(a, owner), average(a["local"], owner)])
    else:
        raise ValueError(k)
    if not np.isfinite(z).all() or len(z) != len(boundaries(p)[0]):
        raise ValueError("alignment")
    return z


def diagnose(p):
    if p not in ["cal", "valid"]:
        raise ValueError("development only")
    a = read(p)
    g, st = boundaries(p)
    owner = mapping(p).owner[:, ::2]
    out = {}
    y = truth(p)
    ok = usable(p)[g]
    c = categories(a["cell"].astype("f"))
    v = categories(a["scene"].astype("f"))[np.nonzero(owner)[0]]
    for name, z in [
        ("average", average(c, owner)),
        ("peak", maxima(c, owner)),
        ("scene", v),
    ]:
        # All diagnostics keep the same labels regardless of the prompt.
        out[name] = {
            k: float(average_precision_score(y[ok], z[ok, i]))
            for k, i in [
                ("bark", 0),
                ("dog", 7),
                ("contrast", 8),
                ("dog_vs_cat", 9),
                ("dog_vs_people", 10),
            ]
        }
    print(p, out, flush=True)
    save(out, RES / (p + "_local58.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=("valid", "cal"))
    for p in ap.parse_args().parts:
        diagnose(p)
