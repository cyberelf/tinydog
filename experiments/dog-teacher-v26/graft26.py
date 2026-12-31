"""Controlled self-training from positive bags and untagged negatives."""

import argparse
import json
import time

import fit19
import lightgbm as lgb
import numpy as np
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from fit12 import boundaries
from learn13 import score_model, truth
from learner14 import BASE, HOUSE, columns, sample
from learning import display, save, stats
from partial26 import MODELS, RES, WEAK, outputs, partial


def configs():
    out = {}
    for tag in ("negative", "hard", "confidence", "soft"):
        for tree in ("lgb", "cat"):
            if tree == "cat" and tag == "soft":
                continue
            key = "w26_" + tree + "_" + tag
            out[key] = {
                "key": key,
                "vocal": False,
                "parts": HOUSE,
                "cols": BASE,
                "mode": "full",
                "target": "broad",
                "play": tree == "cat",
                "weight": 0.46,
                "weak": tag,
                "tree": tree,
            }
    return out


def extra(c):
    target, weight = partial(outputs(), c["weak"])
    keep = weight > 0
    x = columns(WEAK, c["cols"])
    return x[keep], target[keep], weight[keep] * c["weight"]


def score(p, c, models):
    x = columns(p, c["cols"])
    preds = [
        score_model(tree, x)
        if c["tree"] == "cat"
        else tree.predict(x, num_threads=2, raw_score=True)
        for tree in models
    ]
    z = np.mean(preds, 0).astype("f")
    if not np.isfinite(z).all() or len(z) != len(boundaries(p)[0]):
        raise ValueError("scores")
    np.save(CACHE / p / (c["key"] + ".npy"), z)
    return z


def apply(p, key):
    obj = json.loads((RES / (key + ".json")).read_text())
    c = obj["cfg"]
    models = [
        CatBoostClassifier().load_model(str(MODELS / f))
        if c["tree"] == "cat"
        else lgb.Booster(model_file=str(MODELS / f))
        for f in obj["models"]
    ]
    return score(p, c, models)


def train(c):
    key = c["key"]
    path = RES / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("incompatible model")
        return
    data = [sample(p, c) for p in c["parts"]]
    if c["play"]:
        data.append(
            fit19.extra(fit19.configs()[("b19_" if c["vocal"] else "w19_") + "review"])
        )
    if c["weight"]:
        data.append(extra(c))
    x, y, w = [np.concatenate(a) for a in zip(*data, strict=True)]
    del data
    print(key, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("nonfinite features")
    trees = []
    names = []
    for seed, depth, n in ((1901, 5, 250), (1907, 6, 295), (1913, 7, 320)):
        if c["tree"] == "cat":
            tree = CatBoostClassifier(
                iterations=n,
                depth=depth,
                learning_rate=0.062,
                random_seed=seed,
                thread_count=2,
                verbose=False,
                l2_leaf_reg=6.0,
                allow_writing_files=False,
                rsm=0.56,
                random_strength=1.0,
                border_count=96,
            )
            tree.fit(x, y.astype("i"), sample_weight=w)
            f = key + "_" + str(seed) + ".cbm"
        else:
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.055,
                "num_leaves": 2 ** (depth - 1) - 1,
                "min_data_in_leaf": 30,
                "lambda_l2": 6.0,
                "max_bin": 95,
                "feature_fraction": 0.48,
                "bagging_fraction": 0.87,
                "bagging_freq": 3,
                "feature_fraction_bynode": 0.78,
                "verbosity": -1,
                "num_threads": 2,
                "deterministic": True,
                "force_col_wise": True,
                "seed": seed,
            }
            tree = lgb.train(
                params,
                lgb.Dataset(x, label=y, weight=w),
                num_boost_round=200 - (depth - 5) * 26,
            )
            f = key + "_" + str(seed) + ".txt"
        tree.save_model(str(MODELS / f))
        trees.append(tree)
        names.append(f)
        print(key, seed, time.strftime("%T"), flush=True)
    del x
    p = "valid" if c["vocal"] else "cal"
    ok = usable(p)[boundaries(p)[0]]
    q = stats(score(p, c, trees)[ok], truth(p)[ok])
    display(key, q)
    if not c["vocal"]:
        score("weak", c, trees)
    save(
        {
            "cfg": c,
            "models": names,
            "rows": len(y),
            "positive_weight": float(y.sum()),
            "metrics": q,
        },
        path,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    for key in ap.parse_args().keys:
        train(configs()[key])
