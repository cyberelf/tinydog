"""Cross-fitted timing based on recordings with a confirmed animal.

The outer folds hold out recordings. Timing labels are never inferred from a weak
positive. Score features are from independent pre-fitted encoders/classifiers.
Optional animal calibration recordings come from a different training partition.
"""

import argparse
import time

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from factor12 import fit, matrix
from fit12 import boundaries
from gate11 import split
from learn13 import RES, M, truth
from learning import catfit, report, save
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tables11 import layout, maps

BASIC = "w12_aux w12_near w12_all w12_strict w12_event w12_veto w12_edge extend_room full_conditional full_near".split()
PREV = {"w12_aux": 0.48415, "w12_near": 0.04767, "w12_event": 0.34034}
PARTS = ("cal", "animaldev", "weak")


def dynamics(p, keys=BASIC):
    g, st = boundaries(p)
    x = matrix(p, keys).astype("f")
    limit = np.r_[st[1:], len(x)]
    ix = np.arange(len(g))

    def cursor(d):
        return np.minimum(np.maximum(ix + d, st[g]), limit[g] - 1)

    # Summaries of the present acoustic decision and its two neighbours.
    prev = x[cursor(-1)]
    nxt = x[cursor(1)]
    low = np.minimum(prev, nxt)
    high = np.maximum(prev, nxt)
    peak = np.maximum.reduceat(x, st)[g]
    floor = np.minimum.reduceat(x, st)[g]
    trend = np.mean(x, axis=1)
    return np.column_stack(
        [
            x,
            low,
            high,
            peak,
            floor,
            peak - x,
            x - floor,
            x - (prev + nxt) * 0.5,
            np.minimum(trend[cursor(2)], trend[cursor(-2)]),
            np.maximum(trend[cursor(2)], trend[cursor(-2)]),
            trend,
            x.std(1),
            x.min(1),
            x.max(1),
        ]
    )


def measure(p):
    m = index(p)
    files = m["files"]
    g, a, b = layout(files)
    st = np.array([f[2] for f in files])[g]
    aa, bb, c, d, e = maps(p, ["atst", "passt", "asbeats", "m2d", "asit"])
    tags = np.mean(
        [
            aa[:, 768:].astype("f"),
            bb[:, 768:].astype("f"),
            c[:, :20].astype("f"),
            d[:, :20].astype("f"),
            e[:, :20].astype("f"),
        ],
        axis=0,
    )
    cp = np.mean(
        [q[:, :3].astype("f") for q in maps(p, ["cp_atst", "cp_passt", "cp_beats"])],
        axis=0,
    )
    primary = tags[:, :8].max(1)
    energy = (
        np.memmap(CACHE / p / "energy.bin", mode="r", dtype="f").reshape(-1, 4).mean(1)
    )
    signal = np.column_stack(
        [
            primary,
            tags[:, 1:4].max(1),
            tags[:, 4:7].max(1),
            tags[:, 7],
            tags[:, 10:12].max(1),
            tags[:, 12],
            tags[:, 13:18].max(1),
            cp[:, 0],
            cp[:, 1],
            cp[:, 2],
            primary - tags[:, 10:12].max(1),
            primary - tags[:, 12],
            energy,
        ]
    )
    pos = np.arange(-12, 37)
    row = signal[np.clip(a[:, None] + pos, st[:, None], b[:, None] - 1)]
    center = row[:, 12:37]
    inner = center[:, 3:-3].max(1)
    border = np.maximum(center[:, :3].max(1), center[:, -3:].max(1))
    outside = np.maximum(row[:, :12].max(1), row[:, 37:].max(1))
    back = np.maximum(row[:, :12].mean(1), row[:, 37:].mean(1))
    z = center.max(1)
    avg = center.mean(1)
    return np.column_stack(
        [
            z,
            avg,
            inner,
            border,
            outside,
            back,
            inner - border,
            inner - outside,
            z - outside,
            avg - back,
            np.minimum(row[:, :12].max(1), row[:, 37:].max(1)),
            center.std(1),
        ]
    )


def table(p, which):
    if which == "time":
        return matrix(p, BASIC)
    if which == "neighbors":
        return dynamics(p)
    if which == "detail":
        return np.column_stack([dynamics(p), measure(p)])
    raise ValueError(which)


def save_head(model, k):
    if isinstance(model, CatBoostClassifier):
        name = k + ".cbm"
        model.save_model(str(M / name))
        return name
    name = k + ".npz"
    np.savez(M / name, coef=model[0], bias=model[1])
    return name


def run_head(model, x):
    if isinstance(model, CatBoostClassifier):
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=2)
    return x @ model[0] + model[1]


def train(x, y, w, mode):
    if mode == "bounded":
        prior = np.array([PREV.get(k, 0.045) for k in BASIC])
        z = fit(x, y, w, prior / prior.sum(), 0.007)
        return [(z[1:], z[0])]
    if mode == "linear":
        us = StandardScaler().fit(x, sample_weight=w)
        a = np.maximum(us.scale_, 0.025)
        m = LogisticRegression(C=0.04, solver="lbfgs", max_iter=300, tol=1e-7)
        m.fit((x - us.mean_) / a, y, sample_weight=w)
        coef = m.coef_[0] / a
        return [(coef, float(m.intercept_[0] - coef @ us.mean_))]
    if mode == "tree":
        return [
            catfit(x, y, w, seed, d, it, 0.055)
            for seed, d, it in [(1321, 4, 148), (1327, 5, 168)]
        ]
    raise ValueError(mode)


def evaluate(k, spec, parts):
    which, mode, animal, negative = spec
    source = ["cal", "animaldev"]

    def cat(key):
        return np.concatenate([parts[p][key] for p in source])

    f = cat("fold")
    y = cat("y")
    z = cat("known")
    x = cat(which)
    weight = np.concatenate(
        [
            np.ones(len(parts[p]["fold"])) * (1.0 if p == "cal" else animal)
            for p in source
        ]
    )
    weight *= np.where(z, 1.0, negative)
    output = {p: np.full(len(d["fold"]), np.nan) for p, d in parts.items()}
    files = []
    for i in [*range(5), -1]:
        a = (f != i) & (weight > 0)
        models = train(x[a], y[a], weight[a], mode)
        if i == -1:
            files = [save_head(m, k + "_" + str(j)) for j, m in enumerate(models)]
            continue
        for p, records in parts.items():
            test = records["fold"] == i
            output[p][test] = np.mean(
                [run_head(m, records[which][test]) for m in models], axis=0
            )
    metrics = {}
    for p, t in output.items():
        assert np.isfinite(t).all()
        np.save(CACHE / p / (k + ".npy"), t.astype("f"))
        if p != "weak":
            d = parts[p]
            a = d["known"]
            metrics[p] = report(d["y"][a], t[a] >= 0)
    print(
        k,
        *[
            "%.2f" % (100 * m[t])
            for m in metrics.values()
            for t in ["precision", "recall", "f1"]
        ],
        time.strftime("%T"),
        flush=True,
    )
    save(
        dict(
            cfg=dict(
                cols=BASIC,
                table=which,
                mode=mode,
                parts=source,
                animal_weight=animal,
                negative_weight=negative,
                calibrated=True,
            ),
            heads=files,
            conditional=metrics,
        ),
        RES / (k + ".json"),
    )


def apply(p, k):
    from learn13 import read

    spec = read(k)
    x = table(p, spec["cfg"]["table"])
    pred = []
    for path in spec["heads"]:
        if path.endswith(".npz"):
            with np.load(M / path) as s:
                z = run_head((s["coef"], s["bias"]), x)
        else:
            z = run_head(CatBoostClassifier().load_model(str(M / path)), x)
        pred.append(z)
    z = np.mean(pred, axis=0).astype("f")
    np.save(CACHE / p / (k + ".npy"), z)
    return z


CASES = {
    "st13_control": ("time", "bounded", 0.0, 0.0),
    "st13_prior": ("time", "bounded", 0.42, 0.0),
    "st13_linear": ("neighbors", "linear", 0.50, 0.025),
    "st13_timing": ("detail", "linear", 0.50, 0.0),
    "st13_tree": ("detail", "tree", 0.65, 0.04),
    "st13_scene": ("neighbors", "tree", 0.41, 0.0),
}


def main(names):
    parts = {}
    for p in PARTS:
        g, _ = boundaries(p)
        scene = truth(p, "dog")
        d = dict(known=scene[g], fold=split(scene)[g])
        if p != "weak":
            d["y"] = truth(p)
        for which in sorted(set(CASES[name][0] for name in names)):
            d[which] = table(p, which)
        parts[p] = d
    for name in names:
        evaluate(name, CASES[name], parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(CASES))
    main(ap.parse_args().names)
