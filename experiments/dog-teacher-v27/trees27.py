"""Matched controls with the same labels and seeds as V19 and V24."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from assets27 import MODELS, RES
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from fit12 import boundaries
from learn13 import score_model, truth
from learner14 import BASE, HOUSE, columns, sample
from learning import display, save, stats
from views27 import features


def configs():
    out = {}
    for v, parts, prefix in (
        (True, ["strong"], "b27_"),
        (False, ["room"], "w27room_"),
        (False, HOUSE, "w27_"),
    ):
        for tag, mix, form in [
            ("raw", False, "raw"),
            ("stems", False, "full"),
            ("ref", True, ""),
            ("normal", True, "raw"),
            ("addon", True, "narrow"),
            ("full", True, "full"),
        ]:
            for model in ["lgb", "cat"]:
                if model == "cat" and tag not in {"ref", "normal", "full"}:
                    continue
                if prefix == "w27room_" and model == "cat":
                    continue
                name = prefix + tag + ("_cat" if model == "cat" else "")
                out[name] = {
                    "key": name,
                    "tree": model,
                    "vocal": v,
                    "parts": parts,
                    "cols": BASE,
                    "mode": "full",
                    "target": "broad",
                    "mix": mix,
                    "view": form,
                }
    return out


def view(p, c, x=None, extension=features):
    if c["mix"] and x is None:
        x = columns(p, c["cols"])
    if not c["view"]:
        return x
    v = extension(p, c["view"])
    return np.column_stack([x, v]) if c["mix"] else v


def fetch(p, c, extension=features):
    x, y, w = sample(p, c)
    keep = usable(p)[boundaries(p)[0]]
    if not np.array_equal(truth(p)[keep], y):
        raise ValueError("unaligned training set")
    if not c["view"]:
        return x, y, w
    q = extension(p, c["view"])[keep]
    return (np.column_stack([x, q]) if c["mix"] else q), y, w


def score(p, c, models, extension=features):
    x = view(p, c, extension=extension)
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


def apply(p, key, *, extension=features, dest=RES, weights=MODELS):
    obj = json.loads((dest / (key + ".json")).read_text())
    c = obj["cfg"]
    models = [
        CatBoostClassifier().load_model(str(weights / f))
        if c["tree"] == "cat"
        else lgb.Booster(model_file=str(weights / f))
        for f in obj["models"]
    ]
    return score(p, c, models, extension)


def train(c, delay=False, *, extension=features, dest=RES, weights=MODELS):
    key = c["key"]
    path = dest / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("incompatible model")
        return
    data = [fetch(p, c, extension) for p in c["parts"]]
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
        tree.save_model(str(weights / f))
        trees.append(tree)
        names.append(f)
        print(key, seed, time.strftime("%T"), flush=True)
    del x
    p = "valid" if c["vocal"] else "cal"
    ok = usable(p)[boundaries(p)[0]]
    q = stats(score(p, c, trees, extension)[ok], truth(p)[ok])
    display(key, q)
    if not c["vocal"] and not delay:
        score("weak", c, trees, extension)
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
    ap.add_argument("--defer-weak", action="store_true")
    ap.add_argument("--weak-only", action="store_true")
    args = ap.parse_args()
    for key in args.keys:
        if args.weak_only:
            apply("weak", key)
        else:
            train(configs()[key], args.defer_weak)
