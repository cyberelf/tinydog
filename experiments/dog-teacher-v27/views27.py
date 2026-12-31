"""Source-set summaries. All comparisons are recording-local and invariant to stem order."""

import argparse

import numpy as np
from assets27 import RES
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import report, save


def load(p):
    a = CACHE / p
    g, st = boundaries(p)
    if not (a / "separated27.done").exists():
        raise ValueError("incomplete " + p)
    q = np.load(a / "sep27.npy", mmap_mode="r")
    if q.shape != (len(g), 11, 114):
        raise ValueError("bad separation")
    return q, g, st


def picked(q):
    return q[..., 69:76].max(-1)


def quick(p):
    if p not in ("valid", "cal"):
        raise ValueError(p)
    q, g, st = load(p)
    y = truth(p)
    keep = usable(p)[g]
    anydog = np.maximum.reduceat(y, st)[g]
    views = picked(q)
    voice = q[:, 0, 0] >= 0.5
    z = views[:, 1:9].max(1)
    out = {}
    for label, s in [
        ("raw", views[:, 0]),
        ("stems", z),
        ("either", np.maximum(views[:, 0], z)),
        ("pooled", views[:, 9]),
        ("rest", views[:, 10]),
    ]:
        t = s >= 0.5
        m = report(y[keep], t[keep])
        x = keep & voice
        alerts = int((t & keep & ~anydog).sum())
        out[label] = {
            "overall": m,
            "high_speech": report(y[x], t[x]),
            "false_on_empty": alerts,
        }
        print(
            p,
            label,
            m["tp"],
            m["fp"],
            m["fn"],
            "high speech",
            out[label]["high_speech"]["tp"],
            out[label]["high_speech"]["fp"],
            "empty",
            alerts,
            flush=True,
        )
    save(
        {"windows": int(keep.sum()), "speech": int((keep & voice).sum()), "views": out},
        RES / (p + "_raw27.json"),
    )


def offset(g, k):
    i = np.arange(len(g))
    j = np.maximum(0, np.minimum(len(g) - 1, i + k))
    return np.where(g == g[j], j, i)


def summary(a):
    return np.stack(
        [
            picked(a),
            a[..., 70],
            a[..., 71:74].max(-1),
            a[..., 74],
            a[..., 75],
            a[..., 67],
            a[..., 68],
            a[..., 76:81].max(-1),
            a[..., 81:100].max(-1),
            a[..., 0],
            a[..., 1:13].max(-1),
            a[..., 13:19].max(-1),
            a[..., 19:23].max(-1),
            a[..., 33:35].max(-1),
            a[..., 36],
            a[..., 40],
            a[..., 37:40].max(-1),
            a[..., 41:46].max(-1),
            a[..., 49:52].max(-1),
            a[..., 100],
            a[..., 101:110].max(-1),
            a[..., -4],
            a[..., -3] - a[..., -4],
            a[..., -1] - a[..., -2],
        ],
        -1,
    )


def log(x):
    return np.log(x.clip(0.00001, 1.0))


def canonical(stem, st):
    # Resolve ties deterministically once for each entire track. Two fully equal
    # tracks are interchangeable, including for the neighboring-window features.
    order = np.empty((len(st), 8), dtype=int)
    mass = np.add.reduceat(stem[:, :, 0].astype("d"), st, axis=0)
    for i, (a, b) in enumerate(zip(st, np.r_[st[1:], len(stem)], strict=True)):
        if len(np.unique(mass[i])) == 8:
            order[i] = np.argsort(mass[i])
        else:
            order[i] = sorted(
                range(8), key=lambda k: (mass[i, k], stem[a:b, k].tobytes())
            )
    g = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(stem)]))
    return stem[np.arange(len(stem))[:, None], order[g]]


def build(q, g, st, mode):
    raw = summary(q[:, 0])
    if mode == "raw":
        core = raw
        main = raw[:, :21]
    else:
        stem = canonical(summary(q[:, 1:9]), st)
        pool = summary(q[:, 9])
        rest = summary(q[:, 10])
        dog = stem[:, :, 0]
        best = dog.argmax(1)
        n = np.arange(len(g))
        salient = stem[n, best]
        winner = salient[:, 0]
        level = stem[:, :, 21] - raw[:, None, 21]
        scaled = (
            log(dog)
            + 0.35 * level.clip(-9, 0)
            - 0.8 * stem[:, :, 7]
            - 0.42 * stem[:, :, 9]
        )
        main = stem[n, scaled.argmax(1)]
        evidence = stem[:, :, 15] + 0.35 * stem[:, :, 14]
        air = stem[
            n, (log(evidence) + 0.30 * level.clip(-8, 0) - stem[:, :, 9]).argmax(1)
        ]
        x = np.column_stack(
            [
                log(winner) - log(raw[:, 0]),
                log(pool[:, 0]) - log(raw[:, 0]),
                log(winner) - log(rest[:, 0]),
                log(main[:, 0]) - log(main[:, 7]),
                log(winner) - log(salient[:, 9]),
                main[:, 21] - raw[:, 21],
                salient[:, 21] - raw[:, 21],
                air[:, 21] - raw[:, 21],
                log(air[:, 15]) - log(air[:, 9]),
                scaled.max(1),
                np.sort(dog, axis=1)[:, -2],
                np.sort(evidence, axis=1)[:, -2],
                dog.mean(1),
                np.log1p(20 * dog).mean(1),
                np.exp(level * 2).sum(1),
                (dog * stem[:, :, 9]).max(1),
                (dog * stem[:, :, 7]).max(1),
                (dog * np.exp(level.clip(-8, 0))).max(1),
                (evidence * np.exp(level.clip(-8, 0))).max(1),
            ]
        )
        sides = []
        for k in [-2, -1, 1, 2]:
            other = offset(g, k)
            sides.append(
                np.column_stack(
                    [
                        dog[other, best],
                        evidence[other, best],
                        scaled[other, best],
                        (dog * dog[other]).max(1),
                        (evidence * evidence[other]).max(1),
                        level[other, best],
                        stem[other, best, 9],
                    ]
                )
            )
        if mode == "narrow":
            core = np.column_stack([salient, pool, air, rest, x, *sides])
        elif mode == "full":
            core = np.column_stack(
                [
                    raw,
                    salient,
                    main,
                    air,
                    pool,
                    rest,
                    stem.max(1),
                    stem.mean(1),
                    x,
                    *sides,
                ]
            )
        else:
            raise ValueError(mode)
        main = np.column_stack(
            [
                salient[:, :8],
                x[:, :10],
                pool[:, 0],
                air[:, 15],
                air[:, 14],
                rest[:, 0],
                raw[:, 0],
                main[:, 0],
                stem[:, :, 9].max(1),
            ]
        )
    # Same time extent for raw and separated versions.
    nearby = np.stack([main[offset(g, k)] for k in (-2, -1, 0, 1, 2)], 0)
    high = np.maximum.reduceat(main, st, axis=0)[g]
    avg = np.add.reduceat(main, st, axis=0)[g] / np.bincount(g)[g, None].astype("f")
    out = np.column_stack(
        [
            core,
            nearby[1],
            nearby[3],
            nearby.max(0),
            nearby.mean(0),
            high,
            avg,
            main - avg,
        ]
    ).astype("f")
    if not np.isfinite(out).all():
        raise ValueError("nonfinite input")
    return out


def features(p, mode):
    q, g, st = load(p)
    return build(q, g, st, mode)


def verify(p):
    q, g, st = load(p)
    j = np.random.default_rng(2703).permutation(8) + 1
    a = q[:, np.r_[0, j, 9, 10], :]
    for mode in ["raw", "narrow", "full"]:
        x = build(q, g, st, mode)
        y = build(a, g, st, mode)
        off = abs(x - y).max()
        print(mode, x.shape, "max delta", off, flush=True)
        if not np.allclose(x, y, atol=0.00002, rtol=0.00001):
            raise ValueError("sensitive to output order")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("p", choices=["valid", "cal"])
    args = ap.parse_args()
    quick(args.p)
    verify(args.p)
