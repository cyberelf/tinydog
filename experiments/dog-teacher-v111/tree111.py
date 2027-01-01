"""Small boosted detectors for sound changes. Features only use preceding ticks."""

from argparse import ArgumentParser
from pathlib import Path
import json
import time
import numpy as np
from catboost import CatBoostClassifier
from clean14 import usable
from event102 import clipped, groups, EPS
from learn13 import refs
from rolling103 import load, DEV, STEP, SR, ends
from rolling105 import TMP as CED
from score103 import development, grade

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local111")
TRAIN = {
    "voice": ["strong"],
    "room": ["room"],
    "mix": ["room", "strong"],
    "plus": ["room", "strong", "animal", "extra"],
}
STYLES = ["onset", "event", "active", "pulse"]
SEEDS = [11101, 11111]


def inputs(p, kind):
    n, c, prob, _ = load(p)
    q = prob[
        :, [*range(69, 81), 0, 36, 38, 40, 41, 42, 62, 63, 64, 67, 68, 82, 132, 133]
    ]
    v = np.log(q + 1e-5) - np.log(1.00001 - q)
    channels = [v]
    if kind in ["twin", "trio"]:
        a = np.load(CED / (p + ".npy"), mmap_mode="r")[:, :177].reshape(-1, 3, 59)
        channels.extend([a[:, j, :20].astype("f") for j in [0, 1, 2]])
    if kind == "trio":
        from short108 import TMP as CP

        x = np.load(CP / "5" / (p + ".npy"), mmap_mode="r")[:, :90].astype("f")
        channels.extend([x[:, 30:50], x[:, 50:70]])
        channels[0] = np.concatenate([channels[0], x[:, :30]], 1)
    return n, c, channels


def describe(c, channels):
    k = np.arange(sum(c))
    begin = np.repeat(c.cumsum() - c, c)
    if any(len(x) != len(k) for x in channels):
        raise ValueError("tick mapping")
    obs = []
    for x in channels:
        dog = x[:, :7]
        competitor = x[:, 7:12]
        best = dog.max(1)
        cat = competitor.max(1)
        alt = x[:, 12:20].max(1)
        obs.append(
            np.column_stack(
                [best, dog[:, 0], dog[:, 1], cat, alt, best - cat, best - alt]
            )
        )
    a = np.column_stack(obs)
    out = [*channels, a]
    for delay in [1, 3, 6, 10, 14]:
        prev = a[np.maximum(k - delay, begin)]
        out += [prev, a - prev]
    z = np.stack([a[np.maximum(k - i, begin)] for i in range(15)])
    for y in [z[:3], z[3:10], z[7:]]:
        out.extend([np.amax(y, 0), np.mean(y, 0), np.std(y, 0)])
    peak = z[:3].mean(0) - z[5:13].mean(0)
    out.extend([peak, a - np.max(z[2:], 0)])
    return np.column_stack(out).astype("f")


def causal_test():
    rng = np.random.default_rng(111)
    c = np.array([7, 22, 18])
    x = [rng.normal(size=(int(sum(c)), 26)).astype("f") for _ in range(2)]
    a = describe(c, x)
    for start, length in zip(c.cumsum() - c, c):
        for k in range(1, int(length) + 1):
            stop = start + k
            b = describe(
                np.array([min(k, 15)]), [v[max(start, stop - 15) : stop] for v in x]
            )
            np.testing.assert_allclose(b[-1], a[stop - 1], rtol=1e-6, atol=1e-6)
    return int(sum(c))


def labels(n, iv):
    intervals = clipped(dict(samples=n, reference=iv))
    t = ends(n) / SR
    since = np.full(len(t), np.inf)
    vocal = np.full(len(t), np.inf)
    lag = np.full(len(t), np.inf)
    for ep in groups(intervals):
        when = t - ep[0][0]
        since[when > EPS] = when[when > EPS]
    for l, r in intervals:
        keep = t > l + EPS
        vocal[keep] = (t - l)[keep]
        lag[keep] = np.minimum(lag[keep], (t - r)[keep])
    return np.stack([since, vocal, lag], -1)


def task(z, positive_file, kind):
    begin, call, lag = z.T
    if kind == "active":
        y = lag < 0.25 - EPS
        wt = np.where((call < 0.10) & y, 0.22, np.where(begin < 0.50, 2.0, 1.0))
    elif kind == "onset":
        y = begin <= 0.60 + EPS
        wt = np.where(
            begin < 0.12,
            0.2,
            np.where(y, 2.0, np.where((lag < 0.5) & (begin < 1.5), 0.5, 1.0)),
        )
    elif kind == "event":
        y = begin <= 1.0 + EPS
        wt = np.where(
            begin < 0.13,
            0.1,
            np.where(
                begin <= 0.5 + EPS,
                3.0,
                np.where(y, 1.0, np.where(lag < 0.48, 0.13, 1.0)),
            ),
        )
    elif kind == "pulse":
        y = call <= 0.55 + EPS
        wt = np.where(
            call < 0.10, 0.12, np.where(y, 2.0, np.where(lag < 0.55, 0.2, 1.0))
        )
    else:
        raise ValueError(kind)
    wt *= np.where(positive_file, 1.0, 1.35)
    return y, wt


def dataset(parts, choice):
    blocks = []
    layout = {}
    for p in parts:
        n, c, raw = inputs(p, choice)
        x = describe(c, raw)
        keep = usable(p, strict=True)
        y = refs(p)
        active = np.repeat(keep, c)
        t = np.concatenate([labels(s, r["broad"]) for s, r in zip(n, y, strict=True)])
        files = np.repeat([bool(r["broad"]) for r in y], c)
        layout[p] = dict(files=int(sum(keep)), ticks=int(sum(active)))
        blocks.append((x[active], t[active], files[active]))
        del x
    return tuple(np.concatenate(z) for z in zip(*blocks)), layout


def fit(kind, domain, styles, seeds, threads):
    test = causal_test()
    folder = MODELS / kind
    folder.mkdir(exist_ok=True, parents=True)
    samples, layout = dataset(TRAIN[domain], kind)
    x, target, positive = samples
    for style in styles:
        y, w = task(target, positive, style)
        for seed in seeds:
            tag = f"{domain}_{style}_{seed}"
            dst = folder / (tag + ".cbm")
            if dst.is_file():
                continue
            start = time.time()
            m = CatBoostClassifier(
                iterations=275,
                learning_rate=0.078,
                depth=5 if seed == SEEDS[0] else 6,
                random_seed=seed,
                l2_leaf_reg=5.0,
                rsm=0.55,
                thread_count=threads,
                loss_function="Logloss",
                verbose=False,
                allow_writing_files=False,
                border_count=72,
            )
            m.fit(x, y.astype(int), sample_weight=w)
            m.save_model(str(dst))
            record = dict(
                domain=domain,
                kind=kind,
                style=style,
                seed=seed,
                layout=layout,
                features=x.shape[1],
                positive=int(y.sum()),
                ticks=len(y),
                trees=m.tree_count_,
                prefixes=test,
            )
            (RES / kind / (tag + ".json")).write_text(
                json.dumps(record, indent=2) + "\n"
            )
            print(
                record, round(time.time() - start, 1), time.strftime("%T"), flush=True
            )


def predict(x, kind, domain, styles, seeds, threads):
    out = {}
    for style in styles:
        z = []
        for seed in seeds:
            m = CatBoostClassifier()
            m.load_model(str(MODELS / kind / f"{domain}_{style}_{seed}.cbm"))
            z.append(
                m.predict(x, prediction_type="RawFormulaVal", thread_count=threads)
            )
        out[style] = np.mean(z, 0)
    if len(out) > 1:
        out["mean"] = np.mean(list(out.values()), axis=0)
    if set(styles) == set(STYLES):
        out["early"] = 0.45 * out["event"] + 0.30 * out["active"] + 0.25 * out["pulse"]
    return out


def evaluate(p, kind, domain, styles, seeds, threads, title):
    d, _, _ = development(p)
    n, c, raw = inputs(p, kind)
    if not np.array_equal(n, d.n):
        raise ValueError("order")
    x = describe(c, raw)
    bank = predict(x, kind, domain, styles, seeds, threads)
    np.savez(TMP / kind / f"{title}_{p}_raw.npz", **bank)
    grade(d, bank, title, RES / kind, TMP / kind)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("domain", choices=TRAIN)
    ap.add_argument("--input", choices=["yam", "twin", "trio"], default="yam")
    ap.add_argument("--styles", choices=STYLES, nargs="+", default=STYLES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--parts", nargs="+", choices=DEV)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--title")
    a = ap.parse_args()
    for f in [RES, TMP, MODELS]:
        (f / a.input).mkdir(parents=True, exist_ok=True)
    if not a.grade:
        fit(a.input, a.domain, a.styles, a.seeds, a.threads)
    for p in a.parts or []:
        evaluate(
            p,
            a.input,
            a.domain,
            a.styles,
            a.seeds,
            a.threads,
            a.title or (a.domain + "111"),
        )
