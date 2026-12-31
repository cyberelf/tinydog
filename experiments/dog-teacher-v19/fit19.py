"""Re-train timing with independent canine play recordings and fixed source weights.
No supervised score is reported on the added sessions once they become training data.
"""

import argparse
import json
import time
import numpy as np
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from control19 import labels
from files19 import RES, ROOT
from fit12 import boundaries
from learn13 import truth, score_model
from learner14 import HOUSE, BASE, sample, columns
from learning import display, save, stats

MODELS = ROOT / "models"


def configs():
    recipes = {}
    for prefix, parts, target in [
        ("b19", ["strong"], "vocal"),
        ("w19", HOUSE, "broad"),
    ]:
        for suffix, scale, filtering, near in (
            ("ref", 0.0, "off", False),
            ("review", 0.30, "all", False),
            ("agree", 0.45, "agree", False),
            ("core", 0.45, "clear", False),
            ("near", 0.25, "agree", True),
            ("near_ref", 0.0, "off", True),
            ("play", 1.0, "all", False),
        ):
            key = prefix + "_" + suffix
            recipes[key] = dict(
                key=key,
                parts=parts if suffix != "play" else [],
                target="broad",
                mode="near" if near else "full",
                cols=BASE,
                play=target,
                extra=scale,
                policy=filtering,
            )
    return recipes


def extra(c):
    screen = json.loads((RES / "screen19.json").read_text())
    if screen["source"] != "play" or not set(
        ["cal", "valid", "test", "fresh"]
    ).issubset(screen["compared"]):
        raise ValueError("missing signal check")
    g, st = boundaries("play")
    rows = np.ones(len(st), bool)
    rows[screen["excluded"]] = False
    x = columns("play", c["cols"])
    y = labels(c["play"])
    alt = labels(c["play"], 2)
    w = np.ones(len(y)) * c["extra"]
    if c["policy"] == "agree":
        w *= np.where(y == alt, 1.0, 0.08)
    if c["policy"] == "clear":
        core = labels("core")
        # Avoid penalizing breath, motion or uncertain vocalizations as negatives.
        w *= np.where((y & ~core) | (y != alt) | (~y & labels("all_dog")), 0.0, 1.0)
    ok = rows[g] & (w > 0)
    return x[ok], y[ok], w[ok]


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
        sets.append(extra(c))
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
