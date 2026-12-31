"""File-level species probes with recording exclusions made before fitting and scaling."""

import argparse
import json

import numpy as np
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries, feature, load
from learner14 import ALL, labels
from learning import display, save, stats
from linear12 import features as normalize
from linear12 import pool, raw
from sklearn.svm import LinearSVC

from domain14 import MODEL as M
from domain14 import RES

TRAIN = ALL + ["domestic"]


def assess(p, z, t):
    mask = usable(p)
    return stats(z[mask], labels(p, t)[mask])


def features(p, k):
    if k == "d14_yam":
        d = load(p, "yam")
        _, st = boundaries(p)
        return pool(d, st, d[:, 67:81].max(1))
    if k == "d14_embed":
        return raw(p, "yam")
    raise ValueError(k)


def representation(p, k):
    if k.startswith("d14_"):
        return features(p, k)
    if k in ("yam", "atst", "passt", "scores"):
        return raw(p, k)
    if k in (
        "eat13_scene",
        "eat13_cls",
        "aves13_cls",
        "aves13_scene",
        "scene12",
        "cedscene12",
    ):
        return feature(p, k)
    raise ValueError(k)


def train(key, parts, columns, target="dog"):
    if not set(parts) <= set(TRAIN):
        raise ValueError(parts)
    masks = {p: usable(p) for p in parts}
    y = np.concatenate([labels(p, target)[masks[p]] for p in parts])
    w = np.concatenate(
        [
            np.full(
                masks[p].sum(),
                dict(room=1.0, animal=0.63, extra=0.42, background=0.53, domestic=0.53)[
                    p
                ],
            )
            for p in parts
        ]
    )
    heads = []
    dev = ("cal", "weak")
    predictions = {p: [] for p in dev}
    for k in columns:
        x = np.concatenate([representation(p, k)[masks[p]] for p in parts])
        mu = x.mean(0, dtype="d").astype("f")
        sd = x.std(0)
        sd = np.maximum(sd, 0.035 * np.median(sd) + 1.0e-5)
        xt = normalize(x, mu, sd).astype("d")
        print(key, k, xt.shape, int(y.sum()), flush=True)
        models = [
            LinearSVC(C=c, dual=True, random_state=1303, max_iter=4000, tol=5.0e-5).fit(
                xt, y, sample_weight=w
            )
            for c in (1.0, 9.0)
        ]
        coef = np.mean([m.coef_[0] for m in models], axis=0)
        intercept = np.mean([m.intercept_[0] for m in models])
        head = key + "_" + k + ".npz"
        np.savez(M / head, mu=mu, sd=sd, coef=coef, bias=intercept)
        heads.append(head)
        for p in dev:
            z = 3 * (normalize(representation(p, k), mu, sd) @ coef + intercept)
            predictions[p].append(z)
            display(f"{k} {p}", assess(p, z, target))
    summary = {}
    for p, z in predictions.items():
        pred = np.mean(z, axis=0)
        np.save(CACHE / p / (key + ".npy"), pred)
        summary[p] = assess(p, pred, target)
        display(key + " " + p, summary[p])
    save(
        dict(
            cfg=dict(parts=parts, target=target, cols=columns),
            heads=heads,
            metrics=summary,
        ),
        RES / (key + ".json"),
    )


def apply(p, key):
    spec = json.loads((RES / (key + ".json")).read_text())
    pred = []
    for k, path in zip(spec["cfg"]["cols"], spec["heads"], strict=True):
        with np.load(M / path) as f:
            pred.append(
                3
                * (
                    normalize(representation(p, k), f["mu"], f["sd"]) @ f["coef"]
                    + f["bias"]
                )
            )
    v = np.mean(pred, axis=0)
    np.save(CACHE / p / (key + ".npy"), v)
    return v


FAMILIES = {
    "house": (ALL, ["atst", "passt", "yam", "scores"]),
    "bio": (ALL, ["eat13_cls", "eat13_scene", "aves13_cls", "aves13_scene"]),
    "houseyam": (ALL, ["yam", "d14_yam"]),
    "domyam": (TRAIN, ["yam", "d14_yam"]),
    "domeat": (TRAIN, ["eat13_cls", "eat13_scene"]),
    "domaves": (TRAIN, ["aves13_cls", "aves13_scene"]),
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="+", choices=FAMILIES)
    args = ap.parse_args()
    for k in args.families:
        for target in ("dog", "cat"):
            train("sv14_" + k + "_" + target, *FAMILIES[k], target)
