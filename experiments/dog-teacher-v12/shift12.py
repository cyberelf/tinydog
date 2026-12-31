"""Learn a fine temporal boundary from shifted training windows.

Supervision is sampled four times more densely than evaluation. At inference
every prediction still belongs to the original 1 s window and 0.5 s hop.
No other window's class annotation is visible to the model.
"""

import argparse
import time

import numpy as np
from cache11 import CACHE, index
from catboost import CatBoostClassifier
from fit12 import RES, M, boundaries, info, read
from learning import display, save, stats, training_truth
from tables11 import maps


def series(p):
    a, b, c, d, e = maps(p, ["atst", "passt", "m2d", "asit", "asbeats"])
    tags = np.stack(
        [a[:, 768:], b[:, 768:], c[:, :20], d[:, :20], e[:, :20]], axis=2
    ).astype("f")
    extr = np.mean(
        [c[:, 20:].astype("f"), d[:, 20:].astype("f"), e[:, 20:].astype("f")], 0
    )
    cp = np.stack(
        [v[:, :3] for v in maps(p, ["cp_atst", "cp_passt", "cp_beats"])], 2
    ).astype("f")
    mobile = np.mean([v[:, :19].astype("f") for v in maps(p, ["mn10", "mn40"])], 0)
    energy = np.fromfile(CACHE / p / "energy.bin", dtype="f").reshape(-1, 4)
    db = energy.mean(1)
    dt = np.zeros((len(db), 3), "f")
    for _, n, a, b in index(p)["files"]:
        u = db[a:b]
        dt[a:b] = np.column_stack([u - u.max(), u - u.mean(), np.diff(u, prepend=u[0])])
    z = tags.mean(2)
    cpavg = cp.mean(2)
    dog = z[:, :8].max(1)
    bark = z[:, 1:4].max(1)
    other = z[:, 4:7].max(1)
    cat = z[:, 10:12].max(1)
    human = z[:, 12:18].max(1)
    main = np.column_stack(
        [
            dog,
            bark,
            other,
            z[:, 0],
            z[:, 7],
            z[:, 8],
            cat,
            human,
            cpavg,
            cp[:, 0],
            mobile[:, 2:9].max(1),
            mobile[:, 9:14].max(1),
            dog - cat,
            dog - human,
            cpavg[:, 0] - cpavg[:, 1],
            dt,
        ]
    )
    rich = np.column_stack(
        (tags.reshape(len(z), -1), extr, cp.reshape(len(z), -1), mobile, dt)
    )
    return main, rich


def locations(files, step):
    starts = np.array([r[2] for r in files])
    stops = np.array([r[3] for r in files])
    lens = np.array([max(1, 1 + (n - 16000) // step) for _, n, _, _ in files])
    g = np.repeat(np.arange(len(lens)), lens)
    ts = (np.arange(len(g)) - (lens.cumsum() - lens)[g]) * step
    return g, ts, starts, stops


def columns(p, step=8000):
    d = CACHE / p
    cache = d / ("phase12_" + str(step) + ".npy")
    if cache.exists():
        return np.load(cache)
    files = index(p)["files"]
    x, u = series(p)
    g, ts, starts, stops = locations(files, step)
    peak = np.maximum.reduceat(x, starts, axis=0)
    mean = np.add.reduceat(x, starts, axis=0) / (stops - starts)[:, None]
    chunks = []
    for j in range(0, len(g), 320):
        ids = g[j : j + 320]
        q = ts[j : j + 320] / 640
        a = starts[ids, None]
        b = stops[ids, None]
        r = np.arange(-12, 37)[None, :] + np.floor(q[:, None]).astype(int) + a
        i = np.maximum(a, np.minimum(r, b - 1))
        h = np.maximum(a, np.minimum(r + 1, b - 1))
        f = (q % 1).astype("f")[:, None, None]

        def interp(v, i, h):
            return v[i] * (1 - f) + v[h] * f

        v = interp(x, i, h)
        rich = interp(u, i[:, 12:37], h[:, 12:37])
        core = v[:, 12:37]
        cen = core.max(1)
        side = np.maximum(v[:, :12].max(1), v[:, 37:].max(1))
        feat = [
            rich.max(1),
            rich.mean(1),
            cen,
            core.mean(1),
            core.std(1),
            peak[ids],
            mean[ids],
            cen - peak[ids],
            cen - side,
        ]
        for r, s in [
            (0, 8),
            (8, 12),
            (12, 16),
            (16, 22),
            (22, 27),
            (27, 33),
            (33, 37),
            (37, 41),
            (41, 49),
        ]:
            feat.append(v[:, r:s].mean(1))
        for j0 in (12, 37):
            before = v[:, j0 - 4 : j0].mean(1)
            after = v[:, j0 : j0 + 4].mean(1)
            feat.extend([after - before, v[:, j0] - v[:, j0 - 1]])
        chunks.append(np.column_stack(feat).astype("f"))
    result = np.vstack(chunks)
    if step == 8000:
        assert np.array_equal(g, boundaries(p)[0])
    if not np.isfinite(result).all():
        raise ValueError("non-finite features")
    np.save(cache, result)
    return result


def example(p, step):
    if p not in ("strong", "room", "animal", "extra"):
        raise ValueError(p)
    files = index(p)["files"]
    groups, start, a, b = locations(files, step)
    m = np.bincount(groups)
    off = 0
    y = np.zeros(len(groups), bool)
    edge = np.full(len(y), 1e4)
    for n, item in zip(m, info(p), strict=True):
        sl = slice(off, off + n)
        t = start[sl] / 16000
        for l, r in item["broad"]:
            y[sl] |= (l < t + 1) & (r > t)
            edge[sl] = np.minimum(
                edge[sl], np.minimum(np.abs(l - t - 1), np.abs(r - t))
            )
        off += n
    verify = 8000 % step == 0
    if verify:
        assert np.array_equal(y[start % 8000 == 0], training_truth(p))
    return columns(p, step), y, edge


def fit(p, aux=False):
    dev = "valid" if p == "strong" else "cal"
    k = "shift12_" + p + ("_aux" if aux else "")
    x, y, e = example(p, 2000)
    w = np.ones(len(y), "f")
    if aux:
        x2, y2, e2 = example("animal", 8000)
        w = np.r_[w, np.full(len(y2), 0.25 if p == "strong" else 1.0)]
        x, y, e = np.row_stack([x, x2]), np.r_[y, y2], np.r_[e, e2]
    print(time.strftime("%T"), k, x.shape, flush=True)
    devs = [dev] if p == "strong" else ["cal", "weak"]
    a = {d: columns(d) for d in devs}
    ref = training_truth(dev)
    heads = []
    predictions = {d: [] for d in devs}
    for seed, depth, it, bonus in [
        (1283, 5, 275, 0),
        (1289, 6, 300, 1.5),
        (1291, 7, 345, 0.6),
    ]:
        model = CatBoostClassifier(
            depth=depth,
            iterations=it,
            learning_rate=0.065,
            random_seed=seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
            l2_leaf_reg=8.0,
            rsm=0.47,
            border_count=96,
        )
        model.fit(x, y.astype(int), sample_weight=w * (1 + bonus * np.exp(-e / 0.13)))
        fn = k + "_" + str(seed) + ".cbm"
        model.save_model(str(M / fn))
        heads.append(dict(file=fn, seed=seed, depth=depth, it=it, extra_weight=bonus))
        for d in devs:
            predictions[d].append(
                model.predict(a[d], prediction_type="RawFormulaVal", thread_count=3)
            )
        display(k + " " + str(seed), stats(np.mean(predictions[dev], 0), ref))
    for d in devs:
        np.save(CACHE / d / (k + ".npy"), np.mean(predictions[d], 0))
    save(
        dict(
            cfg=dict(train=p, aux=aux, step=2000),
            heads=heads,
            metrics=stats(np.mean(predictions[dev], 0), ref),
        ),
        RES / (k + ".json"),
    )


def predict(p, k):
    f = CACHE / p / (k + ".npy")
    if f.exists():
        return np.load(f)
    a = columns(p)
    z = np.mean(
        [
            CatBoostClassifier()
            .load_model(str(M / h["file"]))
            .predict(a, prediction_type="RawFormulaVal", thread_count=3)
            for h in read(k)["heads"]
        ],
        0,
    )
    np.save(f, z)
    return z


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=("strong", "room"))
    ap.add_argument("--aux", action="store_true")
    args = ap.parse_args()
    for p in args.parts:
        fit(p, args.aux)
