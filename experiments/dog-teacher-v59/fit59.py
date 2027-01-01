"""Matched within-file retrieval and reference classifiers with source-disjoint targets."""

import argparse
import time

import lightgbm as lgb
import numpy as np
from base55 import dev
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from grid55 import assemble, build, read
from learn13 import truth
from learning import display, save, stats
from sklearn.linear_model import LogisticRegression
from source55 import FAMILIES
from within59 import MODELS, RES, VIEWS, work

CASES = {
    "control": ("local", "linear"),
    "vote": ("pool", "linear"),
    "views": ("specific", "linear"),
    "contrast": ("contrast", "linear"),
    "tree": ("local", "tree"),
    "match": ("specific", "tree"),
    "change": ("contrast", "residual"),
    "inside": ("specific", "inside"),
}
SEEDS = [5531, 5537, 5557]


def initial(x):
    return 0.85 * x[:, [0, 1, 2, 3, 4]].mean(1) + 0.15 * x[:, 5]


def fit(name, kind, x, y, weight):
    if kind == "linear":
        m = x.mean(0)
        s = x.std(0).clip(0.2)
        clf = LogisticRegression(C=0.023, max_iter=800, tol=2e-7)
        clf.fit((x - m) / s, y, sample_weight=weight)
        np.savez(
            MODELS / (name + ".npz"),
            mean=m,
            sd=s,
            intercept=clf.intercept_,
            weight=clf.coef_[0],
        )
        return
    for j, seed in enumerate(SEEDS):
        params = {
            "objective": "binary",
            "learning_rate": 0.048,
            "num_leaves": [7, 11, 15][j],
            "min_data_in_leaf": 52,
            "lambda_l2": 8.0,
            "max_bin": 71,
            "feature_fraction": 0.76,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "num_threads": 2,
            "deterministic": True,
            "force_col_wise": True,
            "seed": seed,
        }
        d = lgb.Dataset(
            x,
            label=y,
            weight=weight,
            init_score=initial(x) if kind == "residual" else None,
        )
        learner = lgb.train(
            params, d, num_boost_round=45 if kind == "residual" else 115
        )
        learner.save_model(str(MODELS / (name + "_" + str(seed) + ".txt")))


def predict(name, kind, x):
    if kind == "linear":
        with np.load(MODELS / (name + ".npz")) as z:
            return z["intercept"] + ((x - z["mean"]) / z["sd"]) @ z["weight"]
    vals = []
    for seed in SEEDS:
        model = lgb.Booster(model_file=str(MODELS / (name + "_" + str(seed) + ".txt")))
        vals.append(model.predict(x, raw_score=True, num_threads=2))
    return np.mean(vals, axis=0) + (initial(x) if kind == "residual" else 0.0)


def fields(raw, scene, n, parts, b):
    local = build(raw, scene, n)["local"]
    out = [np.load(work(p, b)) for p in parts]
    z = np.vstack(out).reshape(len(raw), len(VIEWS), 2, 11)
    mean = z.mean(1)
    pool = mean.reshape(len(raw), -1)
    # Positive vs negative similarity, nearest vote and agreement between views.
    delta = z[:, :, :, [3, 6, 7, 8, 10]]
    diff = (delta - delta.mean(1, keepdims=True)).reshape(len(raw), -1)
    return {
        "local": local,
        "pool": np.column_stack([local, pool]),
        "contrast": np.column_stack([local, pool, diff]),
        "specific": np.column_stack([local, z.reshape(len(raw), -1)]),
    }


def apply(p, key):
    b = key[0] + "55"
    raw, scene, n = read(p, b)
    x = fields(raw, scene, n, [p], b)
    vals = {}
    for tag, (view, kind) in CASES.items():
        a = predict(key + "_" + tag, kind, x[view])
        if len(a) != len(raw) or not np.isfinite(a).all():
            raise ValueError("prediction")
        if tag in ("control", "tree"):
            name = "neighbors" if tag == "control" else "change"
            expected = np.load(CACHE / p / (b + "_" + name + ".npy"))
            np.testing.assert_allclose(a, expected, atol=2e-5, rtol=2e-5)
        np.save(CACHE / p / (key + "_" + tag + ".npy"), a.astype("f"))
        vals[tag] = a
    return vals


def train(key):
    b = key[0] + "55"
    parts = FAMILIES[b]
    raw, scene, n, y, c, w = assemble(parts, b)
    x = fields(raw, scene, n, parts, b)
    for tag, (view, kind) in CASES.items():
        weight = w * np.where(c, 1.0, 0.07) if kind == "inside" else w
        fit(key + "_" + tag, kind, x[view], y, weight)
        print(key, tag, x[view].shape, time.strftime("%T"), flush=True)
    out = {}
    for p in dev(b):
        vals = apply(p, key)
        if p == "weak":
            continue
        ok = usable(p)[boundaries(p)[0]]
        for k, v in vals.items():
            out[k] = stats(v[ok], truth(p)[ok])
            display(k, out[k])
    save(
        {"parts": parts, "windows": len(y), "teacher_control": True, "diagnostic": out},
        RES / (key + "_train.json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=["b59", "w59"])
    for k in ap.parse_args().keys:
        train(k)
