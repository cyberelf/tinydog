"""Reproduce the V19 trees, changing only the targets on added windows."""

import argparse
import json
import time

import fit19
import numpy as np
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from fit12 import boundaries
from learn13 import score_model, truth
from learner14 import columns, sample
from learning import display, save, stats
from notes56 import WEAK, select
from select56 import MODELS, RES


def configs():
    out = {}
    for case in ["clear", "extended"]:
        for label in ["teacher", "heard"]:
            key = "w56_" + case + "_" + label
            out[key] = {
                **fit19.configs()["w19_review"],
                "key": key,
                "case": case,
                "label": label,
            }
    return out


def annotated(c):
    keep, y, pseudo, w, _ = select(c["case"] == "extended")
    target = y if c["label"] == "heard" else pseudo
    return columns(WEAK, c["cols"])[keep], target[keep], w[keep]


def apply(p, key):
    r = json.loads((RES / (key + ".json")).read_text())
    x = columns(p, r["cfg"]["cols"])
    z = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODELS / f)), x)
            for f in r["models"]
        ],
        0,
    ).astype("f")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def train(c):
    key = c["key"]
    out = RES / (key + ".json")
    if out.exists():
        if json.loads(out.read_text())["cfg"] != c:
            raise ValueError("changed options")
        return
    sets = [sample(p, c) for p in c["parts"]]
    if c["extra"]:
        sets.append(fit19.extra(c))
    sets.append(annotated(c))
    x, y, w = [np.concatenate(a) for a in zip(*sets, strict=True)]
    del sets
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("bad data")
    print(key, x.shape, int(y.sum()), float(w.sum()), time.strftime("%T"), flush=True)
    p = "valid" if c["play"] == "vocal" else "cal"
    ok = usable(p)[boundaries(p)[0]]
    gold = truth(p)[ok]
    val = columns(p, c["cols"])
    models = []
    pred = []
    for seed, d, n in ((1901, 5, 250), (1907, 6, 295), (1913, 7, 320)):
        tree = CatBoostClassifier(
            iterations=n,
            depth=d,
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
        name = key + "_" + str(seed) + ".cbm"
        tree.save_model(str(MODELS / name))
        models.append(name)
        pred.append(score_model(tree, val))
        z = np.mean(pred, 0).astype("f")
        q = stats(z[ok], gold)
        display(key + " " + str(seed), q)
    np.save(CACHE / p / (key + ".npy"), z)
    save(
        dict(
            cfg=c,
            models=models,
            training=dict(count=len(y), positive=int(y.sum())),
            metrics=q,
        ),
        out,
    )
    if p == "cal":
        apply("weak", key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=configs())
    for k in ap.parse_args().keys:
        train(configs()[k])
