"""Fit a dose-response study of weakly timed, privately assembled sound mixtures."""

import argparse
import json
import time

import fit19
import lightgbm as lgb
import numpy as np
from assets24 import MODELS, RES, STORE
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from fit12 import boundaries
from learn13 import score_model, truth
from learner14 import BASE, HOUSE, columns, sample
from learning import display, save, stats
from mix24 import targets


def configs():
    out = {}
    for vocal, parts in [(True, ["strong"]), (False, HOUSE)]:
        pre = "b24_" if vocal else "w24_"
        for tag, scale, play in [
            ("ref", 0, False),
            ("light", 0.12, False),
            ("half", 0.50, False),
            ("solo", 1.0, False),
            ("both", 0.22, True),
            ("cb", 0.20, False),
            ("cbplay", 0.20, True),
        ]:
            key = pre + tag
            out[key] = dict(
                key=key,
                vocal=vocal,
                parts=[] if tag == "solo" else parts,
                cols=BASE,
                mode="full",
                target="broad",
                play=play,
                weight=scale,
                tree="cat" if tag.startswith("cb") else "lgb",
            )
    return out


def extra(c):
    rows = json.loads((STORE / "train24.json").read_text())
    allowed = np.load(STORE / "ready24.npy")
    if len(rows) != len(boundaries("mix24")[1]):
        raise ValueError("manifest")
    for r in rows:
        if not all(allowed[s["source"]] for s in r["parts"]):
            raise ValueError("unsafe component")
    y = targets()
    x = columns("mix24", c["cols"])
    w = np.full(len(y), c["weight"])
    return x, y, w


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
            params = dict(
                objective="binary",
                metric="binary_logloss",
                learning_rate=0.055,
                num_leaves=2 ** (depth - 1) - 1,
                min_data_in_leaf=30,
                lambda_l2=6.0,
                max_bin=95,
                feature_fraction=0.48,
                bagging_fraction=0.87,
                bagging_freq=3,
                feature_fraction_bynode=0.78,
                verbosity=-1,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                seed=seed,
            )
            tree = lgb.train(
                params,
                lgb.Dataset(x, label=y.astype("i"), weight=w),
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
    save(dict(cfg=c, models=names, rows=len(y), positive=int(y.sum()), metrics=q), path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    for key in ap.parse_args().keys:
        train(configs()[key])
