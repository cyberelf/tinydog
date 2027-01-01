"""Train the time decision on unseen-source base outputs, including hard negatives."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from base55 import RECIPES, dev
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from grid55 import assemble, build, read
from learn13 import truth
from learning import display, save, stats
from sklearn.linear_model import LogisticRegression
from source55 import FAMILIES, MODELS, RES

CASES = {
    "linear": ("scores", "linear"),
    "neighbors": ("local", "linear"),
    "curve": ("shape", "linear"),
    "leaf": ("scores", "tree"),
    "change": ("local", "tree"),
    "context": ("shape", "tree"),
    "residual": ("shape", "residual"),
    "balanced": ("shape", "balanced"),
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


def apply(p, branch, cases=None):
    raw, scene, n = read(p, branch)
    views = build(raw, scene, n)
    z = {"mean": raw.mean(1), "fixed": initial(views["scores"])}
    for k in cases or CASES:
        view, kind = CASES[k]
        z[k] = predict(branch + "_" + k, kind, views[view])
    if not all(
        np.isfinite(x).all() and len(x) == len(boundaries(p)[0]) for x in z.values()
    ):
        raise ValueError("output")
    for k, v in z.items():
        np.save(CACHE / p / (branch + "_" + k + ".npy"), v)
    return z


def train(branch):
    if branch not in FAMILIES:
        raise ValueError(branch)
    for k in RECIPES:
        spec = json.loads((RES / (branch + "_" + k + ".json")).read_text())
        if spec["cfg"]["parts"] != FAMILIES[branch] or not spec["reload"]:
            raise ValueError("recipe")
    raw, scene, n, y, active, w = assemble(FAMILIES[branch], branch)
    features = build(raw, scene, n)
    for k, (view, kind) in CASES.items():
        weight = w.copy()
        if kind == "balanced":
            # Upweight hard within-recording negatives without labelling an
            # entire positive clip as a positive time interval.
            weight *= np.where(active, 1.0, 0.45)
            weight *= 1 + 0.65 * (active & ~y)
        fit(branch + "_" + k, kind, features[view], y, weight)
        print(branch, k, time.strftime("%T"), flush=True)
    out = {}
    for p in dev(branch):
        vals = apply(p, branch)
        if p == "weak":
            continue
        ok = usable(p)[boundaries(p)[0]]
        target = truth(p)
        for k, v in vals.items():
            out[k] = stats(v[ok], target[ok])
            display(k, out[k])
    save(
        {
            "parts": FAMILIES[branch],
            "windows": len(y),
            "scored": int(y.sum()),
            "columns": {k: v.shape[1] for k, v in features.items()},
            "diagnostic": out,
        },
        RES / (branch + "_stack.json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branches", choices=FAMILIES, nargs="+")
    for b in ap.parse_args().branches:
        train(b)
