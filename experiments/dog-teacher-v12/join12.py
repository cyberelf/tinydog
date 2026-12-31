"""Learn how to combine half-second and full-second evidence without fitting on in-sample predictions."""

import argparse
import time

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from fit12 import RES, M, boundaries, info, load, read
from halfgrid import counts, half_truth, locations
from learning import display, save, stats, training_truth
from sklearn.model_selection import StratifiedGroupKFold


def slices(p):
    n = counts(index(p)["files"])
    g, j = locations(n)
    i = np.flatnonzero(np.diff(g) == 0)
    assert np.array_equal(g[i], boundaries(p)[0])
    return g, j, n, i


def relative(x, g):
    st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    n = np.diff(np.r_[st, len(g)])
    avg = np.add.reduceat(x, st, axis=0) / n[:, None]
    mx = np.maximum.reduceat(x, st, axis=0)
    variability = (
        np.maximum(np.add.reduceat(x * x, st, axis=0) / n[:, None] - avg**2, 0) ** 0.5
    )
    return np.column_stack([mx[g], avg[g], mx[g] - x, x - avg[g], variability[g]])


def neighbors(x, g, r=1):
    u = np.arange(len(g))
    a = (u[:, None] + np.arange(-r, r + 1)).clip(0, len(g) - 1)
    a = np.where(g[a] == g[:, None], a, u[:, None])
    return x[a]


def tables(p):
    g, _, _, i = slices(p)
    a, b, c = [load(p, "half_" + k) for k in ["tag", "wide", "yam"]]
    # Half bins are aligned to the start of each file, including short files.
    core = np.column_stack([a, b, c]).astype("f")
    tags = [a[:, 0:20], a[:, 20:40], b[:, 0:20], b[:, 80:100], b[:, 160:180]]
    avg = np.mean(tags, 0)
    hi = np.max(tags, 0)
    specialist = a[:, [40, 43, 46]]
    z = np.column_stack([avg[:, :13], hi[:, :8], specialist])
    tri = neighbors(z, g)
    half = np.column_stack(
        [
            core,
            tri[:, 0],
            tri[:, 2],
            tri[:, 1] - tri[:, 0],
            tri[:, 1] - tri[:, 2],
            relative(z, g),
        ]
    )
    window = np.column_stack(
        [
            load(p, "basic"),
            load(p, "additional")[:, :80],
            load(p, "compact"),
            z[i],
            z[i + 1],
            np.abs(z[i] - z[i + 1]),
        ]
    )
    return half.astype("f"), window.astype("f")


def decode(p, a, b):
    g, j, n, i = slices(p)
    left = a[i]
    right = a[i + 1]
    raw = np.logaddexp(np.logaddexp(left, right), left + right)
    q = np.column_stack(
        [left, right, np.maximum(left, right), np.minimum(left, right), raw, b, raw - b]
    )
    t = neighbors(q, g[i], 2)
    h = relative(q, g[i])
    return np.column_stack(
        [q, t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 1] - q, t[:, 3] - q, h]
    ).astype("f")


def train(x, y, seed, depth=5, it=242):
    net = CatBoostClassifier(
        iterations=it,
        depth=depth,
        learning_rate=0.071,
        random_seed=seed,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=5.0,
        rsm=0.45,
        random_strength=0.97,
        border_count=80,
    )
    return net.fit(x, y.astype("i"))


def calc(net, x):
    return net.predict(x, prediction_type="RawFormulaVal", thread_count=2)


def scores(p, raw, models):
    feat = decode(p, *raw)
    q = np.mean([calc(m, feat) for m in models], axis=0)
    joint = feat[:, 4]
    base = feat[:, 5]
    return np.column_stack([0.56 * q + 0.21 * joint + 0.23 * base, q, joint, base])


def put(p, k, logits):
    assert np.isfinite(logits).all()
    np.save(CACHE / p / (k + ".npy"), logits[:, 0])
    np.save(CACHE / p / (k + "_all.npy"), logits)


def train_all(p):
    if p not in ("room", "strong"):
        raise ValueError(p)
    k = "join12_" + p
    dev = "cal" if p == "room" else "valid"
    g, _, n, i = slices(p)
    a, b = tables(p)
    gold = [half_truth(p), training_truth(p)]
    present = np.maximum.reduceat(gold[0], n.cumsum() - n)
    source = np.array([row["source"] for row in info(p)])
    oof = [np.full(len(x), np.nan) for x in gold]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=1237)
    arms = [[], []]
    devsets = [dev, "weak"] if p == "room" else [dev]
    val = {d: tables(d) for d in devsets}
    raw = {d: [[], []] for d in devsets}
    print(time.strftime("%T"), k, a.shape, b.shape, flush=True)
    for fold, (tx, ix) in enumerate(cv.split(present, present, source)):
        assert not set(source[tx]) & set(source[ix])
        for j, (x, groups, y) in enumerate(zip((a, b), (g, g[i]), gold, strict=True)):
            use = np.isin(groups, tx)
            model = train(x[use], y[use], 1217 + fold * 4 + j, 5 + fold % 2)
            name = f"{k}_fold{fold}_{j}.cbm"
            model.save_model(str(M / name))
            arms[j].append(name)
            oof[j][~use] = calc(model, x[~use])
            for d in val:
                raw[d][j].append(calc(model, val[d][j]))
            print(time.strftime("%T"), k, fold, j, int(use.sum()), flush=True)
    assert all(np.isfinite(a).all() for a in oof)
    merge = decode(p, *oof)
    stack = []
    models = []
    for j in range(3):
        m = train(merge, gold[1], 1301 + j, depth=3 + j, it=125)
        fn = f"{k}_stack_{j}.cbm"
        m.save_model(str(M / fn))
        stack.append(fn)
        models.append(m)
    for d in devsets:
        result = scores(d, [np.mean(z, axis=0) for z in raw[d]], models)
        put(d, k, result)
        if d == dev:
            metrics = {}
            for h, v in zip(
                ("blend", "stack", "half", "direct"), result.T, strict=True
            ):
                metrics[h] = stats(v, training_truth(d))
                display(k + " " + h, metrics[h])
    save(
        dict(parts=[p], dev=dev, arms=arms, stack=stack, metrics=metrics),
        RES / (k + ".json"),
    )


def predict(p, k):
    f = CACHE / p / (k + ".npy")
    if f.exists():
        return np.load(f)

    def model(fn):
        return CatBoostClassifier().load_model(str(M / fn))

    c = read(k)
    raw = [
        np.mean([calc(model(fn), x) for fn in arm], axis=0)
        for arm, x in zip(c["arms"], tables(p), strict=True)
    ]
    z = scores(p, raw, [model(fn) for fn in c["stack"]])
    put(p, k, z)
    return z[:, 0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for part in ap.parse_args().parts:
        train_all(part)
