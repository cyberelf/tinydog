"""Generalist vs conditional localization and independent species heads.

No filenames, IDs or other metadata enter the features. Reference access is
restricted to development splits. Weak positives are not window labels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from learning import catfit, display, report, save, stats, training_truth
from scene11 import summarize
from scene11 import table as scene_table
from scipy.special import logit
from tables11 import layout

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
M = ROOT / "models"
TRAIN = ("room", "extra", "strong", "animal")
CALIBRATE = ("cal", "weak", "valid")
HOUSE = ("room", "extra")
PLUS = (*HOUSE, "animal")
EXTENDED = ["basic", "compact", "additional"]


def read(k):
    return json.loads((RES / (k + ".json")).read_text())


def load(p, k):
    return np.load(CACHE / p / (k + ".npy")).astype("f")


def boundaries(p):
    g = layout(index(p)["files"])[0]
    return g, np.flatnonzero(np.r_[True, g[1:] != g[:-1]])


def info(p):
    if p not in TRAIN + CALIBRATE:
        raise ValueError("forbidden labels")
    return json.loads((CACHE / p / "supervision.json").read_text())


def lab(p, kind):
    if kind in ("dog", "cat"):
        return np.array(
            [
                kind.capitalize() in v["weak"]
                if p == "weak"
                else bool(v["cat" if kind == "cat" else "broad"])
                for v in info(p)
            ]
        )
    if p not in TRAIN + ("cal", "valid"):
        raise ValueError("no strong labels")
    return training_truth(p, kind)


def frame_context(p):
    g, st = boundaries(p)
    # Combine full-clip and local predictions, retaining the finer grained
    # acoustic evidence of panting, vocalizations and other species.
    old = scene_table(p, "full")
    add = load(p, "additional")[:, :40]
    yam = load(p, "yam")
    semantic = logit(
        np.clip(
            yam[:, [0, 1, 3, 5, 6, 9, 10, 11, 12, 16, *range(32, 49), *range(66, 136)]],
            1e-5,
            1 - 1e-5,
        )
    )
    return np.column_stack([old, summarize(add, g), summarize(semantic, g)])


def feature(p, k):
    f = CACHE / p / (k + ".npy")
    if f.exists():
        return load(p, k)
    g, st = boundaries(p)
    if k == "scene12":
        x = frame_context(p)
    elif k == "cedscene12":
        x = summarize(load(p, "ced_time").reshape(len(g), -1), g)
    elif k == "cedlocal12":
        from ced11 import table

        x = table(p, ("time",))
    elif k == "skill12":
        from halfgrid import counts, locations

        # Relative timing across adjacent half seconds. Keep four bins:
        # current window at 500 ms resolution and one on each side.
        groups, pos = locations(counts(index(p)["files"]))
        a = np.flatnonzero(np.diff(groups) == 0)
        ptr = a[:, None] + np.arange(-1, 3)
        ptr = np.clip(ptr, 0, len(groups) - 1)
        ptr = np.where(groups[ptr] == g[:, None], ptr, a[:, None] + (np.arange(4) > 1))
        assert np.array_equal(groups[a], g)
        t = load(p, "half_tag")
        w = load(p, "half_wide")
        h = np.column_stack([t[:, :49], w[:, :40], w[:, 40:80], w[:, 80:120]])
        four = h[ptr]
        delta = np.minimum(four[:, 1], four[:, 2]) - np.maximum(four[:, 0], four[:, 3])
        x = np.column_stack([four.reshape(len(g), -1), delta])
    elif k == "semantic12":
        y = load(p, "yam")
        idx = np.r_[0:23, 30:61, 66:138, 420:426]
        x = logit(np.clip(y[:, idx], 1e-5, 0.99999))
    else:
        raise ValueError((k, p))
    if not np.isfinite(x).all():
        raise ValueError(k)
    np.save(f, x.astype("f"))
    return x.astype("f")


def matrix(p, cols):
    return np.column_stack([feature(p, k) for k in cols])


def dataset(p, c):
    if p not in TRAIN:
        raise ValueError(p)
    tag = c.get("target", "broad")
    x = matrix(p, c["cols"])
    y = lab(p, tag)
    g, st = boundaries(p)
    present = lab(p, "dog")
    w = np.ones(len(y))
    mode = c["mode"]
    if tag in ("cat", "dog"):
        if p == "extra":
            w *= np.where(y, 1, 0.32)
        if p == "animal":
            hascat = lab(p, "cat")
            w *= np.where(hascat & present, 0.25, 0.72)
            if tag == "dog":
                w *= np.where(present & ~lab(p, "cat"), 0.85, 1)
    else:
        if p == "extra":
            w *= np.where(y, 1, 0.28)
        if p == "animal":
            primitive = lab(p, "bark") | lab(p, "pant") | lab(p, "original")
            w *= np.where(y & ~primitive, 0.32, 0.75)
            w *= np.where(lab(p, "cat")[g] & present[g], 0.3, 1)
        if mode == "conditional":
            w *= present[g]
        elif mode == "near":
            w *= np.where(present[g], 1, 0.08)
        elif mode == "onset":
            # Learn the positive/negative transitions alongside dense interiors.
            rel = np.r_[False, (g[:-1] == g[1:]) & (y[1:] != y[:-1])]
            w[np.r_[rel[1:], False] | rel] *= 2.4
        elif mode == "strict":
            raw = lab(p, "original")
            w *= np.where(y & ~raw, 0.32, 1)
        elif mode == "focus":
            bg = ~present[g]
            w[bg] *= 2.5
            w[bg & lab(p, "cat")[g]] *= 1.7
        elif mode != "full":
            raise ValueError(mode)
    if "scale" in c:
        w *= c["scale"].get(p, 1.0)
    assert len(w) == len(x) and np.isfinite(x).all()
    keep = w > 0
    return x[keep], y[keep], w[keep]


def test(k, p):
    path = CACHE / p / (k + ".npy")
    if not path.exists():
        conf = read(k)
        x = matrix(p, conf["cfg"]["cols"])
        pred = []
        for h in conf["heads"]:
            m = CatBoostClassifier().load_model(str(M / h["file"]))
            pred.append(m.predict(x, prediction_type="RawFormulaVal", thread_count=2))
        z = np.mean(pred, axis=0)
        if not np.isfinite(z).all():
            raise ValueError(k)
        np.save(path, z)
    return load(p, k)


def score(p, z, task):
    if p == "weak" and task not in ("cat", "dog"):
        g, st = boundaries(p)
        f = np.maximum.reduceat(z, st)
        y = lab(p, "dog")
        return dict(
            files=report(y, f >= 0), false_windows=int((~y[g] & (z >= 0)).sum())
        )
    return stats(z, lab(p, task))


def fit(c):
    k = c["name"]
    if (RES / (k + ".json")).is_file():
        print("completed", k, flush=True)
        return
    target = c.get("target", "broad")
    dev = c.get("dev", ["cal", "weak"])
    if not set(dev) <= set(CALIBRATE):
        raise ValueError(dev)
    vals = list(zip(*(dataset(p, c) for p in c["parts"]), strict=True))
    x, y, w = [np.concatenate(t) for t in vals]
    del vals
    print(time.strftime("%T"), k, x.shape, y.sum(), flush=True)
    xv = {p: matrix(p, c["cols"]) for p in dev}
    pred = {p: [] for p in dev}
    seeds = (
        [(1201, 5, 245), (1213, 6, 290), (1217, 7, 310)]
        if target not in ("cat", "dog")
        else [(1201, 4, 165), (1213, 5, 215), (1217, 6, 250)]
    )
    heads = []
    for seed, depth, it in c.get("seeds", seeds):
        clf = catfit(x, y, w, seed, depth, it, 0.062)
        file = k + "_" + str(seed) + ".cbm"
        clf.save_model(str(M / file))
        heads.append(dict(file=file, seed=seed, depth=depth, iterations=it))
        for p in dev:
            pred[p].append(
                clf.predict(xv[p], prediction_type="RawFormulaVal", thread_count=3)
            )
        z = np.mean(pred[dev[0]], axis=0)
        display(k + " " + str(seed), score(dev[0], z, target))
    metrics = {}
    for p in dev:
        f = np.mean(pred[p], axis=0).astype("f")
        np.save(CACHE / p / (k + ".npy"), f)
        metrics[p] = score(p, f, target)
        if "ap" in metrics[p] and p != dev[0]:
            display(k + " " + p, metrics[p])
    save(dict(cfg=c, heads=heads, metrics=metrics), RES / (k + ".json"))


def cases():
    def c(k, parts, cols, mode="full", target="broad", **kw):
        return dict(name=k, parts=parts, cols=cols, mode=mode, target=target, **kw)

    configs = [
        c("s12_tag", HOUSE, ["scene12"], target="dog"),
        c("s12_cat", HOUSE, ["scene12"], target="cat"),
        c("s12_ced", HOUSE, ["scene12", "cedscene12"], target="dog"),
        c("w12_expanded", HOUSE, EXTENDED),
        c("w12_ced", HOUSE, EXTENDED + ["cedlocal12"]),
        c("w12_focus", HOUSE, EXTENDED, "focus"),
        c("w12_edge", ["room"], ["skill12", "basic", "semantic12"], "onset"),
        c(
            "b12_edge",
            ["strong"],
            ["skill12", "basic", "semantic12"],
            "onset",
            dev=["valid"],
        ),
        c(
            "b12_skill",
            ["strong"],
            ["skill12", "basic", "additional", "semantic12"],
            dev=["valid"],
        ),
        c(
            "b12_transfer",
            ["strong", "room"],
            EXTENDED,
            dev=["valid"],
            scale={"room": 0.06},
        ),
        c("s12_wild", PLUS, ["scene12"], target="dog"),
        c("s12_kitty", PLUS, ["scene12"], target="cat"),
        c("s12_aux", ["animal"], ["scene12"], target="dog"),
        c("w12_aux", ["animal"], EXTENDED),
        c("w12_all", PLUS, EXTENDED),
        c("w12_strict", PLUS, EXTENDED, "strict"),
        c("w12_near", PLUS, EXTENDED, "near"),
        c("w12_event", PLUS, ["basic", "additional", "skill12"], "conditional"),
        c("w12_veto", PLUS, EXTENDED + ["semantic12"], "focus"),
        c(
            "b12_wild",
            ["strong", "animal"],
            EXTENDED,
            dev=["valid"],
            scale={"animal": 0.06},
        ),
    ]
    return {cfg["name"]: cfg for cfg in configs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    for k in parser.parse_args().names:
        fit(cases()[k])
