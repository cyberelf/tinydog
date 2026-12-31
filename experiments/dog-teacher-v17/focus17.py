"""Compare equal joint training with generic-dog and speech-specific objectives."""

import argparse
import json
import time
import numpy as np
from catboost import CatBoostClassifier
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learner14 import (
    labels,
    columns,
    sample,
    BASE,
    EVENT,
    HOUSE,
    ALL,
    TIME_SEEDS,
    score_model,
)
from learning import catfit, stats, display, save
from strata17 import MODELS, RES, TRAIN, flags


def recipes():
    cases = {}

    def add(k, parts, cols=BASE, mode="full", **cfg):
        cases[k] = dict(key=k, parts=parts, cols=cols, target="broad", mode=mode, **cfg)

    add("w17_generic", HOUSE, generic=1.9)
    add("w17_speech", HOUSE, voice=1.95)
    add("w17_typed", HOUSE, typed=1.85)
    add("w17_expert", HOUSE, generic=1.8, typed=0.28, inside=0.12)
    add("w17_inside", HOUSE, EVENT, generic=2.0, inside=0.075)
    add(
        "w17_domain",
        ALL,
        generic=2.0,
        typed=0.85,
        voice=1.35,
        scale={"animal": 0.40, "background": 0.35, "extra": 0.71},
    )
    add("w17_space", HOUSE, EVENT, voice=1.85, generic=1.4, inside=0.12)
    add("w17_orig", HOUSE, mode="strict", generic=1.45)
    add("w17_phone", ["room"], generic=1.7, voice=2.0)
    add("w17_related", HOUSE, voice=1.4, related=2.1)
    return cases


def data(p, c):
    if p not in TRAIN:
        raise ValueError("bad partitions")
    x, y, w = sample(p, c)
    g, st = boundaries(p)
    m = usable(p)[g]
    f = flags(p)
    assert np.array_equal(y, f["broad"][m])
    pos = f["broad"]
    present = np.maximum.reduceat(pos, st)
    extra = np.ones(len(pos))
    for key, u in (
        ("generic", f["generic"]),
        ("typed", pos & f["typed"]),
        ("voice", f["speech"]),
        ("related", f["related"]),
        ("inside", ~present[g]),
    ):
        extra[u] *= c.get(key, 1.0)
    scale = extra[m]
    return x, y, w * scale


def train(c):
    k = c["key"]
    target = RES / (k + ".json")
    if target.exists():
        if json.loads(target.read_text())["cfg"] != c:
            raise ValueError("recipe modified")
        return
    x, y, w = [
        np.concatenate(u) for u in zip(*[data(p, c) for p in c["parts"]], strict=True)
    ]
    print(
        k,
        x.shape,
        "weighted",
        round(float(w[y].sum() / w.sum()), 3),
        time.strftime("%T"),
        flush=True,
    )
    dev = columns("cal", c["cols"])
    gold = labels("cal")
    chosen = usable("cal")[boundaries("cal")[0]]
    models = []
    pred = []
    for seed, d, n in TIME_SEEDS:
        tree = catfit(x, y, w, seed, d, n, 0.062)
        file = k + "_" + str(seed) + ".cbm"
        models.append(file)
        tree.save_model(str(MODELS / file))
        pred.append(score_model(tree, dev))
        t = stats(np.mean(pred, axis=0)[chosen], gold[chosen])
        display(k + " " + str(seed), t)
    np.save(CACHE / "cal" / (k + ".npy"), np.mean(pred, axis=0).astype("f"))
    save(dict(cfg=c, heads=models, metrics=t), target)
    apply("weak", k)


def apply(p, k):
    c = json.loads((RES / (k + ".json")).read_text())
    x = columns(p, c["cfg"]["cols"])
    z = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODELS / m)), x)
            for m in c["heads"]
        ],
        axis=0,
    ).astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


if __name__ == "__main__":
    op = argparse.ArgumentParser()
    op.add_argument("keys", nargs="+", choices=recipes())
    for k in op.parse_args().keys:
        train(recipes()[k])
