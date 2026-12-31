"""Compare centered, altered-speed and repeated audio with unmodified recordings."""

import argparse
import json
import time

import numpy as np
from cache11 import CACHE
from catboost import CatBoostClassifier
from clean14 import usable
from edges15 import features
from fit12 import boundaries
from learn13 import SEEDS, score_model, truth
from learning import catfit, display, save, stats
from multiview15 import ENC, MODELS, RES


def data(p, c):
    out = features(p, c["enc"], c["views"], c["kind"])
    if len(out) != len(boundaries(p)[0]):
        raise ValueError("mismatched windows")
    return out


def fit(c):
    k = c["key"]
    f = RES / (k + ".json")
    if f.exists():
        if json.loads(f.read_text())["cfg"] != c:
            raise ValueError("changed recipe")
        return
    part = c.get("part", "strong")
    p, w = ("strong", "valid") if part == "strong" else ("room", "cal")
    keep = usable(p)[boundaries(p)[0]]
    x = data(p, c)[keep]
    y = truth(p)[keep]
    print(k, x.shape, time.strftime("%T"), flush=True)
    val = data(w, c)
    dev = usable(w)[boundaries(w)[0]]
    gold = truth(w)[dev]
    preds = []
    models = []
    weights = np.ones(len(y))
    for seed, d, it in SEEDS:
        clf = catfit(x, y, weights, seed, d, it)
        fn = k + "_" + str(seed) + ".cbm"
        clf.save_model(str(MODELS / fn))
        models.append(fn)
        preds.append(score_model(clf, val))
        q = stats(np.mean(preds, axis=0)[dev], gold)
        display(k + " " + str(seed), q)
    z = np.mean(preds, axis=0).astype("f")
    np.save(CACHE / w / (k + ".npy"), z)
    save(dict(cfg=c, metrics=q, heads=models), f)
    if p == "room":
        apply("weak", k)


def apply(p, k):
    spec = json.loads((RES / (k + ".json")).read_text())
    x = data(p, spec["cfg"])
    pred = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODELS / v)), x)
            for v in spec["heads"]
        ],
        axis=0,
    ).astype("f")
    np.save(CACHE / p / (k + ".npy"), pred)
    return pred


def recipes():
    base = ["plain"]
    both = ["plain", "center"]
    all3 = both + ["faster", "tile"]
    d = {
        "plain": (base, "full"),
        "center": (["center"], "full"),
        "double": (both, "full"),
        "mix": (all3, "full"),
        "add": (all3, "add"),
        "detail": (all3, "split"),
        "salient": (base + ["slower", "gain", "islands"], "split"),
        "total": (all3 + ["slower", "gain", "islands"], "add"),
    }
    bank = {}
    for a in ("b", "w"):
        for suffix, (styles, kind) in d.items():
            k = a + "15_" + suffix
            bank[k] = dict(
                key=k,
                part="strong" if a == "b" else "room",
                enc=list(ENC),
                views=styles,
                kind=kind,
            )
    for k, styles in (
        ("raw", base),
        ("center", ["center"]),
        ("double", both),
        ("all", all3),
    ):
        k = "b15_one_" + k
        bank[k] = dict(key=k, part="strong", enc=["atst"], views=styles, kind="full")
    return bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=recipes())
    a = parser.parse_args()
    for k in a.names:
        fit(recipes()[k])
