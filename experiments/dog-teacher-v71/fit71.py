"""Inject strongly timed environmental recordings at fixed training weights."""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
from archive71 import MODELS, RES, ROOT, STORE
from check27 import settings
from clean14 import usable
from compare21 import describe
from fit12 import boundaries
from fit24 import score
from learn13 import truth
from learner14 import BASE, HOUSE, columns, sample
from learning import display, save, stats
from record16 import Record
from record24 import add
from screen71 import PART
from uncertainty19 import run

BRANCHES = {"b71": ("valid", ["strong"]), "w71": ("cal", HOUSE)}


def configs(b):
    p, parts = BRANCHES[b]
    return {
        name: dict(
            key=b + "_" + name,
            tree="lgb",
            vocal=p == "valid",
            parts=parts,
            cols=BASE,
            mode="full",
            target="broad",
            rule=name,
            weight=w,
        )
        for name, w in [
            ("poly", 0.12),
            ("heavy", 0.5),
            ("mono", 0.12),
            ("agree", 0.12),
            ("short", 0.12),
            ("supported", 0.12),
        ]
    }


def extra(c):
    with np.load(STORE / "evidence71.npz") as src:
        d = {k: src[k] for k in src.files}
    use = d["use"].copy()
    y = d["poly"]
    rule = c["rule"]
    if rule == "mono":
        y = d["mono"]
    if rule == "agree":
        use &= y == d["mono"]
    if rule == "short":
        use &= ~y | d["short"]
    if rule == "supported":
        use &= ~y | d["short"] | (d["peak"] >= 0) | (d["score"] >= 0)
    if np.any(use & ~d["use"]):
        raise ValueError("excluded recording")
    return columns(PART, c["cols"])[use], y[use], np.full(int(use.sum()), c["weight"])


def apply(p, key):
    obj = json.loads((RES / (key + ".json")).read_text())
    return score(
        p, obj["cfg"], [lgb.Booster(model_file=str(MODELS / f)) for f in obj["models"]]
    )


def train(c):
    key = c["key"]
    path = RES / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("incompatible model")
        return
    data = [sample(p, c) for p in c["parts"]]
    data.append(extra(c))
    additional = dict(rows=len(data[-1][1]), positive=int(data[-1][1].sum()))
    x, y, w = [np.concatenate(a) for a in zip(*data, strict=True)]
    del data
    print(key, x.shape, int(y.sum()), additional, time.strftime("%T"), flush=True)
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("dataset")
    trees, names = [], []
    MODELS.mkdir(exist_ok=True)
    for seed, depth in [(1901, 5), (1907, 6), (1913, 7)]:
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
    del x
    p = "valid" if c["vocal"] else "cal"
    ok = usable(p)[boundaries(p)[0]]
    q = stats(score(p, c, trees)[ok], truth(p)[ok])
    display(key, q)
    if not c["vocal"]:
        score("weak", c, trees)
    save(
        dict(
            cfg=c,
            models=names,
            rows=len(y),
            positive=int(y.sum()),
            additional=additional,
            metrics=q,
        ),
        path,
    )


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["ref"] = [b[0] + "24_ref"]
    v["joint"] = v["short"] + v["supported"]
    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        for k in configs(b):
            todo.append((p, b + "_ref_single", b + "_" + k + "_single"))
            todo.append((p, b + "_baseline", b + "_" + k))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals71")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=[*BRANCHES, "record"])
    a = ap.parse_args()
    for b in a.steps:
        if b == "record":
            verify()
            continue
        p, _ = BRANCHES[b]
        for c in configs(b).values():
            train(c)
        describe(p, b, options(b), *settings(p), dest=RES)
