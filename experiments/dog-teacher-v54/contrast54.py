"""Localized CLAP probes. The final sound map is contextual, even for short probes."""

import argparse

import numpy as np
from clean14 import usable
from clock32 import mapping
from encode54 import RES, read
from fit12 import boundaries
from learn13 import truth
from learning import save
from sklearn.metrics import average_precision_score


def grid(size):
    t = np.arange(size + 1, dtype="d") * (10.0 / size)
    a = np.arange(19)[:, None] * 0.5
    w = np.maximum(0, np.minimum(a + 1, t[None, 1:]) - np.maximum(a, t[None, :-1]))
    if not np.allclose(w.sum(1), 1):
        raise ValueError("window-weight sum")
    return w.astype("f")


def reduce(x, owner):
    """Average with exact fractional overlaps. Never cross a chunk."""
    n, t, k = x.shape
    weights = grid(t)
    keep = np.zeros((n, 19, k), dtype="f")
    for i in range(0, n, 96):
        keep[i : i + 96] = weights @ x[i : i + 96].astype("f")
    return keep[owner]


def peaks(x, owner):
    weights = grid(x.shape[1])
    z = np.stack([x[:, row > 0].max(1) for row in weights], axis=1)
    return z[owner].astype("f")


def types(x):
    dog = x[:, np.r_[0:6, 8:18]].max(1)
    cat = x[:, [6, 20, 21]].max(1)
    human = x[:, [7, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]].max(1)
    bark = x[:, [0, 1, 8, 9, 11]].max(1)
    quiet = x[:, [2, 3, 10, 13, 14, 16, 17]].max(1)
    rival = np.maximum(cat, human)
    return np.column_stack(
        [dog, bark, quiet, cat, human, dog - rival, bark - rival, quiet - rival]
    )


def query(a, owner):
    semantic = a["semantic"]
    wide = a["global"].astype("f")[np.nonzero(owner)[0]]
    local = reduce(semantic, owner)
    top = peaks(semantic, owner)
    return local, top, wide


def features(p, k):
    owner = mapping(p).owner[:, ::2]
    a = read(p)
    z = []
    if k in ("mid", "late"):
        z.append(reduce(a[k], owner))
    elif k in ("semantic", "full", "direct"):
        x, y, h = query(a, owner)
        items = [x, y, h]
        z.extend(items)
        if k != "direct":
            z.extend([x - h, y - h])
            z.extend(types(q) for q in [*items, x - h, y - h])
        if k == "full":
            z.extend(reduce(a[v], owner) for v in ["mid", "late"])
    else:
        raise ValueError(k)
    out = np.column_stack(z)
    if not np.isfinite(out).all() or len(out) != len(boundaries(p)[0]):
        raise ValueError("alignment")
    return out


def assess(p):
    if p not in ["valid", "cal"]:
        raise ValueError("development only")
    table = {}
    a = read(p)
    owner = mapping(p).owner[:, ::2]
    q = truth(p)
    ok = usable(p)[boundaries(p)[0]]
    for k, z in zip(["local", "peak", "block"], query(a, owner), strict=True):
        values = types(z)
        table[k] = {
            "dog_ap": float(average_precision_score(q[ok], values[ok, 0])),
            "contrast_ap": float(average_precision_score(q[ok], values[ok, 5])),
        }
    print(p, table, flush=True)
    save(table, RES / (p + "_prompts54.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        assess(p)
