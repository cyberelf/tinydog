"""Half-second retrieval with one vote per reference recording and class.

Each training query is scored out of fold by other recording sources. The
calibration heads never see development labels. A final bank uses all eligible
training recordings. Source identities are not inputs or features.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from fit12 import load
from halfgrid import adjacent_windows, counts, locations, pooling
from learn13 import refs, truth
from learning import save
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
PARTS = {"b40": "strong", "w40": "room"}
VIEWS = [
    "tags",
    "shape",
    "speech",
    "yam",
    "encoder",
    "wav",
    "perch",
    "omni",
    "dog",
    "stem",
]


def features(p, k):
    files = index(p)["files"]
    if k == "tags":
        x = np.column_stack([load(p, "half_" + u) for u in ("tag", "wide", "yam")])
    elif k == "shape":
        x = pooling(
            files,
            np.load(CACHE / p / "views17.npy", mmap_mode="r")[:, 252:].astype("f"),
            ("mean", "max", "std"),
        )
    elif k == "speech":
        from cells25 import layout

        _, _, lengths, start = layout(p)
        g, j = locations(counts(files))
        take = start[g, None] + np.minimum(
            lengths[g, None] - 1, 5 * j[:, None] + np.arange(5)
        )
        raw = np.load(CACHE / p / "speech29.npy", mmap_mode="r")
        x = np.vstack(
            [
                raw[u].astype("f").mean(1)
                for u in np.array_split(take, max(1, len(take) // 192))
            ]
        )
    elif k in ("yam", "stem"):
        z = load(p, "yam_emb" if k == "yam" else "stem27")
        u = adjacent_windows(files, z)
        x = (u[:, :1024] + u[:, 1024:]) * 0.5
    elif k == "encoder":
        x = load(p, "half_repr")
    elif k == "perch":
        x = load(p, "perch15")
    elif k == "omni":
        x = load(p, "hidden16")[:, 2]
    elif k == "dog":
        from dog22 import tracks

        x = pooling(files, tracks(p)[:, 1536:].astype("f"), ("mean",), step=128)
    elif k == "wav":
        from speech14 import tracks

        x = pooling(files, tracks(p), ("mean",), step=96)
    else:
        raise KeyError(k)
    if len(x) != counts(files).sum() or not np.isfinite(x).all():
        raise ValueError("half grid")
    return x.astype("f", copy=False)


def targets(p):
    if p not in PARTS.values():
        raise ValueError("only training labels")
    rec = refs(p)
    h = counts(index(p)["files"])
    active = []
    for n, row in zip(h, rec, strict=True):
        a = np.arange(n) / 2
        y = np.zeros(n, bool)
        for first, last in row["broad"]:
            y |= (a < last) & (a + 0.5 > first)
        active.append(y)
    label = np.concatenate(active)
    g, i = locations(h)
    ok = usable(p)
    ix = np.flatnonzero(i < h[g] - 1)
    if not np.array_equal(label[ix] | label[ix + 1], truth(p)):
        raise ValueError("1 s alignment")
    src = np.array([r["source"] for r in rec])
    _, groups = np.unique(src, return_inverse=True)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=4001)
    train = np.flatnonzero(ok)
    folds = np.full(len(h), -2)
    for f, (_, t) in enumerate(split.split(train, truth(p, "dog")[ok], groups[ok])):
        folds[train[t]] = f
    if not np.array_equal(folds >= 0, ok):
        raise ValueError("coverage")
    for f in range(5):
        if np.intersect1d(groups[(folds >= 0) & (folds != f)], groups[folds == f]).size:
            raise ValueError("cross-fold source")
    return g, label, folds[g]


def standard(x):
    mu = x.mean(0, dtype="d").astype("f")
    std = x.std(0, dtype="d").astype("f")
    sd = np.maximum(std, 0.07 * np.median(std) + 1e-5)
    return mu, sd


def unit(x, mu, sd):
    v = ((x - mu) / sd).clip(-5.0, 5.0)
    v /= np.maximum(np.sqrt((v * v).sum(1, keepdims=True)), 1e-5)
    return v.astype("f2")


def bank(x, g, y):
    mu, sd = standard(x)
    out = {"mu": mu, "sd": sd}
    v = unit(x, mu, sd)
    for tag, a in (("positive", y), ("negative", ~y)):
        files = g[a]
        start = np.flatnonzero(np.r_[True, files[1:] != files[:-1]])
        if len(start) < 16:
            raise ValueError("short reference bank")
        out[tag] = v[a]
        out[tag + "_start"] = start
    return out


def summarize(s, start):
    high = np.maximum.reduceat(s, start, axis=1)
    t = np.partition(high, -16, axis=1)[:, -16:]
    z = -np.sort(-t, axis=1)
    return np.column_stack(
        [
            z[:, 0],
            z[:, :4].mean(1),
            z.mean(1),
            z[:, 0] - z[:, 3],
            high.mean(1),
            high.std(1),
        ]
    )


def retrieve(x, b):
    ref = [b[k].astype("f").T for k in ["positive", "negative"]]
    out = []
    for i in range(0, len(x), 192):
        v = unit(x[i : i + 192], b["mu"], b["sd"]).astype("f")
        a, n = [
            summarize(v @ u, b[t + "_start"])
            for u, t in zip(ref, ["positive", "negative"], strict=True)
        ]
        out.append(np.column_stack([a, n, a - n]))
    return np.concatenate(out)


def apply(p, name, b=None):
    if b is None:
        with np.load(MODELS / (name + ".npz")) as ck:
            b = dict(ck)
    k = name.split("_", 1)[1]
    z = retrieve(features(p, k), b)
    if not np.isfinite(z).all():
        raise ValueError("retrieval")
    np.save(CACHE / p / (name + "_lookup.npy"), z)


def run(branch, k):
    p = PARTS[branch]
    name = branch + "_" + k
    path = RES / (name + ".json")
    if path.is_file():
        if json.loads(path.read_text())["view"] != k:
            raise ValueError("metadata")
        return
    g, y, fold = targets(p)
    start = time.time()
    x = features(p, k)
    print(name, x.shape, time.strftime("%T"), flush=True)
    query = np.full((len(g), 18), np.nan, dtype="f")
    for f in range(5):
        tr = (fold >= 0) & (fold != f)
        te = fold == f
        b = bank(x[tr], g[tr], y[tr])
        query[te] = retrieve(x[te], b)
        print(
            name,
            "fold",
            f,
            round(time.time() - start, 1),
            time.strftime("%T"),
            flush=True,
        )
    ok = fold >= 0
    if not np.array_equal(np.isfinite(query).all(1), ok):
        raise ValueError("out-of-fold coverage")
    np.save(CACHE / p / (name + "_lookup.npy"), query)
    b = bank(x[ok], g[ok], y[ok])
    del x
    np.savez(MODELS / (name + ".npz"), **b)
    info = {
        "part": p,
        "view": k,
        "dimension": len(b["mu"]),
        "positive_segments": len(b["positive"]),
        "negative_segments": len(b["negative"]),
        "positive_sources": len(b["positive_start"]),
        "negative_sources": len(b["negative_start"]),
    }
    for t in ["valid"] if p == "strong" else ["cal", "weak"]:
        apply(t, name, b)
        print(name, t, round(time.time() - start, 1), time.strftime("%T"), flush=True)
    save(info, path)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("branch", choices=PARTS)
    a.add_argument("views", nargs="+", choices=VIEWS)
    arg = a.parse_args()
    for k in arg.views:
        run(arg.branch, k)
