"""Fit re-screened classifiers using whole-recording masks before any learner fit.
File-only supervision never enters the event-timing loss.
"""

import argparse
import json
import time

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from clean14 import usable
from fit12 import boundaries, feature
from learn13 import score_model, truth
from learning import catfit, display, save, stats
from targets import wins

from domain14 import MODEL, RES

ROOM = ["room", "extra"]
HOUSE = ROOM + ["animal"]
ALL = HOUSE + ["background"]
BASE = ["basic", "compact", "additional"]
TAG = ["scene12"]
EVENT = ["basic", "additional", "skill12"]
TIME_SEEDS = [(1201, 5, 245), (1213, 6, 290), (1217, 7, 310)]
CLIP_SEEDS = [(1201, 4, 165), (1213, 5, 215), (1217, 6, 250)]


def labels(p, tag="broad"):
    if p not in ("synthetic", "domestic"):
        return truth(p, tag)
    rec = json.loads((CACHE / p / "supervision.json").read_text())
    if p == "domestic":
        if tag not in ("dog", "cat"):
            raise ValueError("weak supervision has no temporal reference")
        return np.array([tag.capitalize() in r["weak"] for r in rec])
    if tag in ("dog", "cat"):
        return np.array([bool(r["broad" if tag == "dog" else tag]) for r in rec])
    return np.concatenate(
        [wins(r[tag], f[1]) for r, f in zip(rec, index(p)["files"], strict=True)]
    )


def columns(p, cols):
    def view(k):
        if k.startswith("d14_"):
            from ambient14 import features

            return features(p, k)
        return feature(p, k)

    return np.column_stack([view(k) for k in cols]).astype("f", copy=False)


def sample(p, recipe):
    if p not in (*ALL, "strong", "synthetic", "domestic"):
        raise ValueError("training partitions only")
    c = recipe
    tag = c["target"]
    mode = c["mode"]
    y = labels(p, tag)
    g, _ = boundaries(p)
    present = labels(p, "dog")
    cat = labels(p, "cat")
    use = usable(p, c.get("strict_mask", False))
    w = np.ones(len(y))
    if tag in ("dog", "cat"):
        if p == "extra":
            w *= np.where(y, 1.0, 0.32)
        if p in ("animal", "background", "domestic"):
            w *= np.where(cat & present, 0.25, 0.72)
            if tag == "dog":
                w *= np.where(present & ~cat, 0.85, 1.0)
        if mode == "duration" and p != "domestic":
            n = np.bincount(g, weights=labels(p))
            w *= np.where(present, 0.65 + 0.079 * np.minimum(n, 16), 1.0)
        if mode == "species":
            w *= np.where(cat | present, 1.7, 1.0)
    else:
        use = use[g]
        if p == "extra":
            w *= np.where(y, 1.0, 0.28)
        if p in ("animal", "background"):
            primitive = labels(p, "bark") | labels(p, "pant") | labels(p, "original")
            w *= np.where(y & ~primitive, 0.32, 0.75)
            w *= np.where((cat & present)[g], 0.30, 1.0)
        if mode == "conditional":
            w *= present[g]
        elif mode == "near":
            w *= np.where(present[g], 1.0, 0.08)
        elif mode == "strict":
            w *= np.where(y & ~labels(p, "original"), 0.32, 1.0)
        elif mode == "boundary":
            shift = (g[1:] == g[:-1]) & (y[1:] != y[:-1])
            w *= np.where(np.r_[shift, False] | np.r_[False, shift], 2.0, 1.0)
        elif mode == "focus":
            w *= np.where(present[g], 1.0, 0.25)
            z = np.maximum(
                feature(p, "atst")[:, :8].max(1), feature(p, "passt")[:, :8].max(1)
            )
            w[(~y & (z > -2.5)) | (y & (z < -2.8))] *= 1.7
        elif mode != "full":
            raise ValueError(mode)
        if c.get("uncertain") and p in ALL:
            from robust13 import adjust

            y, w = adjust(p, c["uncertain"], y, w)
    w *= c.get("scale", {}).get(p, 1.0)
    use = use & (w > 0.0)
    x = columns(p, c["cols"])
    if len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError((p, tag))
    return x[use], y[use], w[use]


def fit(c):
    key = c["key"]
    path = RES / (key + ".json")
    if path.is_file():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("changed recipe")
        return
    x, y, w = [
        np.concatenate(z) for z in zip(*[sample(p, c) for p in c["parts"]], strict=True)
    ]
    print(key, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    dev = ["cal", "weak"]
    m = {p: columns(p, c["cols"]) for p in dev}
    tag = c["target"]
    pred = {p: [] for p in dev}
    files = []
    clip = tag in ("cat", "dog")
    gold = labels("cal", tag)
    good = usable("cal")
    if not clip:
        good = good[boundaries("cal")[0]]
    for j, d, k in CLIP_SEEDS if clip else TIME_SEEDS:
        clf = catfit(x, y, w, j, d, k, 0.062)
        file = f"{key}_{j}.cbm"
        clf.save_model(str(MODEL / file))
        files.append(file)
        for p in dev:
            pred[p].append(score_model(clf, m[p]))
        display(
            key + " " + str(j), stats(np.mean(pred["cal"], axis=0)[good], gold[good])
        )
    metrics = {}
    for p in dev:
        z = np.mean(pred[p], axis=0).astype("f")
        np.save(CACHE / p / (key + ".npy"), z)
        keep = usable(p)
        kind = tag
        if not clip:
            g, st = boundaries(p)
            if p == "weak":
                z = np.maximum.reduceat(z, st)
                kind = "dog"
            else:
                keep = keep[g]
        metrics[p] = stats(z[keep], labels(p, kind)[keep])
    save(
        dict(
            cfg=c,
            training=dict(n=len(y), positive=int(y.sum())),
            heads=files,
            metrics=metrics,
        ),
        path,
    )


def apply(p, k):
    r = json.loads((RES / (k + ".json")).read_text())
    x = columns(p, r["cfg"]["cols"])
    z = np.mean(
        [
            score_model(CatBoostClassifier().load_model(str(MODEL / f)), x)
            for f in r["heads"]
        ],
        axis=0,
    ).astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


def cases():
    bank = {}

    def add(k, parts, cols, target="broad", mode="full", **kw):
        bank[k] = dict(key=k, parts=parts, cols=cols, target=target, mode=mode, **kw)

    add("s14_tag", ROOM, TAG, "dog")
    add("s14_ced", ROOM, TAG + ["cedscene12"], "dog")
    add("s14_wild", HOUSE, TAG, "dog")
    add("s14_cat", HOUSE, TAG, "cat", "species")
    add("s14_eco", HOUSE, TAG + ["eat13_combo"], "dog")
    add("s14_zoo", ["room", "animal"], TAG + ["eat13_scene", "aves13_scene"], "dog")
    add("s14_duration", ALL, TAG + ["eat13_scene"], "dog", "duration")
    for k, parts in (("home", ALL), ("weak", ALL + ["domestic"])):
        for target in ("dog", "cat"):
            add(
                "s14_" + k + "_" + target,
                parts,
                ["d14_yam", "eat13_scene", "aves13_scene"],
                target,
                "species" if target == "cat" else "full",
            )
    add("w14_aux", ["animal"], BASE)
    add("w14_event", HOUSE, EVENT, mode="conditional")
    add("w14_near", HOUSE, BASE, mode="near")
    add("w14_all", HOUSE, BASE)
    add("w14_rm", ["room"], BASE)
    add(
        "w14_reliable",
        ALL,
        BASE,
        mode="near",
        uncertain="wide",
        scale={"background": 0.58},
    )
    add(
        "w14_back",
        ALL,
        ["basic", "additional", "compact"],
        mode="focus",
        scale={"background": 0.63},
    )
    add("w14_mix", HOUSE + ["synthetic"], BASE, mode="near", scale={"synthetic": 0.48})
    add("w14_sim", ["synthetic"], BASE)
    add(
        "w14_synthetic",
        ["room", "synthetic"],
        EVENT,
        mode="conditional",
        scale={"synthetic": 0.35},
    )
    return bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=cases())
    a = ap.parse_args()
    for k in a.keys:
        fit(cases()[k])
