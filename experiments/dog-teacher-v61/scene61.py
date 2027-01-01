"""Frozen text-audio features for full recordings. Never train on held-out material."""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from clock32 import mapping
from encode54 import read as coarse
from encode58 import read as fine
from learn13 import truth
from learning import display, save, stats
from model58 import UNIQUE
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
BRANCH = {"v61": ["strong"], "s61": ["room", "animal", "extra"], "h61": ["room"]}
STYLES = {
    "labels": ("queries", "linear"),
    "dense": ("dense", "linear"),
    "local": ("both", "linear"),
    "tree": ("queries", "lgb"),
    "paired": ("paired", "linear"),
    "broad": ("broad", "linear"),
    "partners": ("broad", "lgb"),
}


def pool(x, group, files):
    # Ignore padded cells and regions owned by adjoining 10 second blocks.
    t = x.shape[1]
    center = (np.arange(t) + 0.5) * (10 / t if t == 32 else 0.16)
    if t == 64:
        center += 0.0075
    valid = []
    for f, (lo, hi, l, r) in zip(group, files["chunks"], strict=True):
        _, size, a, _ = files["files"][int(f)]
        offset = (lo - a - l) * 0.04
        valid.append(
            (center >= l * 0.04)
            & (center < r * 0.04)
            & (center + offset < size / 16000.0)
        )
    valid = np.array(valid)
    active = group[valid.any(1)]
    if not np.array_equal(np.unique(active), np.arange(len(files["files"]))):
        raise ValueError("empty recording")
    g = np.broadcast_to(group[:, None], valid.shape)[valid]
    st = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    a = x[valid].astype("f")
    n = np.bincount(g)[:, None]
    peak = np.maximum.reduceat(a, st)
    avg = np.add.reduceat(a, st) / n
    spread = np.sqrt(np.maximum(np.add.reduceat(a * a, st) / n - avg**2, 0.0))
    prob = np.exp((a - peak[g]).clip(-50.0, 0.0))
    lse = peak + np.log((np.add.reduceat(prob, st) / n).clip(1.0e-15))
    return np.column_stack([peak, avg, spread, lse]).astype("f")


def create(p):
    a = fine(p)
    c = coarse(p)
    f = index(p)
    g = mapping(p).files
    st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])

    def blocks(k):
        return np.add.reduceat(k.astype("f"), st) / np.bincount(g)[:, None]

    q = pool(a["cell"][:, :, UNIQUE], g, f)
    scene = blocks(a["scene"][:, UNIQUE])
    dense = blocks(a["global_audio"])
    raw = blocks(a["raw"].astype("f").mean(1))
    clap = pool(c["semantic"], g, f)
    high = blocks(c["global"])
    result = {
        "queries": np.column_stack([q, scene]),
        "dense": dense,
        "both": np.column_stack([q, scene, dense]),
        "paired": np.column_stack([q, scene, clap, high]),
        "broad": np.column_stack([q, scene, dense, raw, clap, high]),
    }
    if not all(len(x) == len(st) and np.isfinite(x).all() for x in result.values()):
        raise ValueError("incomplete features")
    print(p, [x.shape for x in result.values()], time.strftime("%T"), flush=True)
    return result


def data(p):
    dest = CACHE / p / "scene61.npz"
    if not dest.is_file():
        temp = dest.with_suffix(".part.npz")
        np.savez(temp, **create(p))
        temp.rename(dest)
    with np.load(dest) as f:
        return dict(f)


def model(key, kind, x, y, w):
    if kind == "linear":
        mean = x.mean(0)
        sd = np.maximum(x.std(0), 0.0001)
        a = ((x - mean) / sd).clip(-5.0, 5.0)
        coef = []
        for c in (0.005, 0.035, 0.18):
            fit = LogisticRegression(C=c, max_iter=700, tol=1.0e-7)
            fit.fit(a, y, sample_weight=w)
            coef.append(np.r_[fit.intercept_, fit.coef_[0]])
        np.savez(MODELS / (key + ".npz"), mean=mean, sd=sd, coef=np.mean(coef, axis=0))
    else:
        for seed, n in [(6101, 7), (6113, 11), (6121, 15)]:
            params = dict(
                objective="binary",
                learning_rate=0.058,
                num_leaves=n,
                min_data_in_leaf=10,
                verbosity=-1,
                num_threads=2,
                lambda_l2=3.0,
                max_bin=63,
                feature_fraction=0.39,
                bagging_fraction=0.9,
                bagging_freq=2,
                deterministic=True,
                force_col_wise=True,
                seed=seed,
            )
            m = lgb.train(
                params, lgb.Dataset(x, label=y, weight=w), num_boost_round=135
            )
            m.save_model(str(MODELS / f"{key}_{seed}.txt"))


def apply(p, b):
    x = data(p)
    out = {}
    for k, (field, kind) in STYLES.items():
        key = b + "_" + k
        a = x[field]
        if kind == "linear":
            with np.load(MODELS / (key + ".npz")) as d:
                z = ((a - d["mean"]) / d["sd"]).clip(-5.0, 5.0) @ d["coef"][1:] + d[
                    "coef"
                ][0]
        else:
            z = np.mean(
                [
                    lgb.Booster(model_file=str(MODELS / f"{key}_{seed}.txt")).predict(
                        a, num_threads=2, raw_score=True
                    )
                    for seed in (6101, 6113, 6121)
                ],
                0,
            )
        if not np.isfinite(z).all():
            raise ValueError("logits")
        out[k] = z
        np.save(CACHE / p / (key + ".npy"), z.astype("f"))
    return out


def train(b):
    parts = BRANCH[b]
    x = [data(p) for p in parts]
    valid = [usable(p) for p in parts]
    labels = [truth(p, "dog") for p in parts]
    y = np.concatenate([a[v] for a, v in zip(labels, valid, strict=True)])
    w = np.concatenate(
        [
            np.full(v.sum(), 1.0 if p in ("strong", "room") else 0.6)
            for v, p in zip(valid, parts, strict=True)
        ]
    )
    for k, (field, kind) in STYLES.items():
        a = np.vstack([r[field][v] for r, v in zip(x, valid, strict=True)])
        model(b + "_" + k, kind, a, y, w)
        print(b, k, a.shape, time.strftime("%T"), flush=True)
    result = {}
    for p in ["valid"] if b == "v61" else ["cal", "weak"]:
        ok = usable(p)
        q = truth(p, "dog")[ok]
        result[p] = {}
        for k, z in apply(p, b).items():
            r = stats(z[ok], q)
            result[p][k] = r
            display(p + " " + k, r)
    save(
        {
            "parts": parts,
            "count": len(y),
            "positive": int(y.sum()),
            "diagnostic": result,
        },
        RES / (b + ".json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=BRANCH)
    for b in ap.parse_args().steps:
        train(b)
