"""Test timing with/without repetition and with an independent mobile encoder."""

import argparse
import json
import time
import numpy as np
from catboost import CatBoostClassifier
from cache11 import CACHE, index
from clean14 import usable
from edges15 import summarize, signed
from fit12 import boundaries, load
from learn13 import truth, score_model
from learner14 import BASE, HOUSE, TIME_SEEDS
from learning import display, save, stats
from tables11 import dense_features
from assets18 import MODELS, RES


def configs():
    recipes = {}
    for key, parts in (("b18", ["strong"]), ("w18", HOUSE)):
        for name, cols, mode in (
            ("rpt", ["repeat18"], "full"),
            ("match", BASE + ["repeat18"], "full"),
            ("chain", ["basic", "additional", "repeat18"], "near"),
            ("eff", ["eff18"], "full"),
            ("mobile", BASE + ["eff18"], "full"),
            ("paired", BASE + ["eff18", "repeat18"], "near"),
            ("inside", ["basic", "eff18", "repeat18"], "conditional"),
        ):
            k = key + "_" + name
            recipes[k] = dict(key=k, parts=parts, columns=cols, mode=mode)
    return recipes


def features(p, k):
    if k == "eff18":
        v = load(p, k)
        return np.column_stack(
            [summarize(p, signed(v)), dense_features(v[:, 20:], index(p)["files"])]
        ).astype("f")
    if k == "repeat18":
        x = load(p, k)
        # Each descriptor carries the local scores, alignment and evidence at a partner.
        shared = [
            j
            for i in range(7, 55, 16)
            for j in (i, i + 1, i + 6, i + 7, i + 8, i + 11, i + 15)
        ]
        rem = [j for j in range(7, 55) if j not in shared]
        return np.column_stack(
            [
                summarize(p, x[:, list(range(7)) + shared]),
                dense_features(x[:, rem], index(p)["files"]),
            ]
        ).astype("f")
    return load(p, k)


def matrix(p, c):
    z = np.column_stack([features(p, k) for k in c["columns"]]).astype("f", copy=False)
    if not np.isfinite(z).all() or len(z) != len(boundaries(p)[0]):
        raise ValueError("invalid input data")
    return z


def sample(p, c):
    if p not in ["strong"] + HOUSE:
        raise ValueError("training only")
    x = matrix(p, c)
    g, st = boundaries(p)
    y = truth(p)
    present = truth(p, "dog")[g]
    w = np.ones(len(y))
    if p == "extra":
        w *= np.where(y, 1.0, 0.28)
    if p == "animal":
        known = truth(p, "bark") | truth(p, "pant") | truth(p, "original")
        w *= np.where(y & ~known, 0.32, 0.75)
        w *= np.where(truth(p, "cat")[g] & present, 0.30, 1.0)
    if c["mode"] == "near":
        w *= np.where(present, 1.0, 0.08)
    elif c["mode"] == "conditional":
        w *= present
    good = usable(p)[g] & (w > 0.0)
    return x[good], y[good], w[good]


def train(c):
    k = c["key"]
    f = RES / (k + ".json")
    if f.exists():
        if json.loads(f.read_text())["cfg"] != c:
            raise ValueError("changed config")
        return
    x, y, w = [
        np.concatenate(v) for v in zip(*[sample(p, c) for p in c["parts"]], strict=True)
    ]
    target = "valid" if "strong" in c["parts"] else "cal"
    val = matrix(target, c)
    keep = usable(target)[boundaries(target)[0]]
    gold = truth(target)[keep]
    print(
        k,
        x.shape,
        round(float(w[y].sum() / w.sum()), 3),
        time.strftime("%T"),
        flush=True,
    )
    fs = []
    pred = []
    for seed, d, n in TIME_SEEDS:
        tree = CatBoostClassifier(
            iterations=n,
            depth=d,
            learning_rate=0.062,
            random_seed=seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
            l2_leaf_reg=6.0,
            rsm=0.56,
            random_strength=1.0,
            border_count=96,
        )
        tree.fit(x, y.astype("int32"), sample_weight=w)
        filename = k + "_" + str(seed) + ".cbm"
        tree.save_model(str(MODELS / filename))
        fs.append(filename)
        pred.append(score_model(tree, val))
        z = np.mean(pred, 0).astype("f")
        q = stats(z[keep], gold)
        display(k + " " + str(seed), q)
    np.save(CACHE / target / (k + ".npy"), z)
    save(dict(cfg=c, heads=fs, metrics=q), f)
    del x
    if target == "cal":
        apply("weak", k)


def apply(p, k):
    r = json.loads((RES / (k + ".json")).read_text())
    x = matrix(p, r["cfg"])
    z = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODELS / f)), x)
            for f in r["heads"]
        ],
        0,
    ).astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    for k in ap.parse_args().keys:
        train(configs()[k])
