"""Regularized linear probes for species, including visual-free animal embeddings.
Per-sample scaling only; population statistics are fitted entirely on training clips.
"""

import argparse

import numpy as np
from cache11 import CACHE
from fit12 import feature, load
from learn13 import ALL, HOUSE, RES, TRAIN, M, assess, read, truth
from learning import display, save
from linear12 import features, raw
from sklearn.svm import LinearSVC


def representation(p, k):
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
    y = np.concatenate([truth(p, target) for p in parts])
    w = np.concatenate(
        [
            np.full(
                len(truth(p, target)),
                dict(room=1.0, animal=0.63, extra=0.42, background=0.53)[p],
            )
            for p in parts
        ]
    )
    heads = []
    dev = ("cal", "weak")
    predictions = {p: [] for p in dev}
    for k in columns:
        x = np.concatenate([representation(p, k) for p in parts])
        mu = x.mean(0, dtype="d").astype("f")
        sd = x.std(0)
        sd = np.maximum(sd, 0.035 * np.median(sd) + 1.0e-5)
        xt = features(x, mu, sd).astype("d")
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
            z = 3 * (features(representation(p, k), mu, sd) @ coef + intercept)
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
    spec = read(key)
    pred = []
    for k, path in zip(spec["cfg"]["cols"], spec["heads"], strict=True):
        with np.load(M / path) as f:
            pred.append(
                3
                * (
                    features(representation(p, k), f["mu"], f["sd"]) @ f["coef"]
                    + f["bias"]
                )
            )
    v = np.mean(pred, axis=0)
    np.save(CACHE / p / (key + ".npy"), v)
    return v


def direct(p, key):
    # Logits centered only by a constant, calibrated later by a grouped downstream model.
    if key == "tag13_eat":
        z = load(p, "eat13_scene")[:, 74] + 1.0
    elif key == "tag13_aves":
        z = load(p, "aves13_scene")[:, 0] + 1.0
    elif key == "tag13_canis":
        z = load(p, "aves13_scene")[:, 3] + 1.0
    else:
        raise ValueError(key)
    np.save(CACHE / p / (key + ".npy"), z)
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["eat", "aves", "ssl", "hybrid", "extended"])
    args = parser.parse_args()
    parts = HOUSE if args.family in ("eat", "aves", "hybrid") else ALL
    variants = dict(
        eat=["eat13_cls", "eat13_scene"],
        aves=["aves13_cls", "aves13_scene"],
        ssl=["atst", "passt", "yam", "scores"],
        hybrid=["aves13_cls", "eat13_cls", "scores"],
        extended=["atst", "passt", "yam", "eat13_cls", "aves13_cls", "scores"],
    )
    for t in ("dog", "cat"):
        train("sv13_" + args.family + "_" + t, parts, variants[args.family], t)
