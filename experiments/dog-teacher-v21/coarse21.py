"""Signal-aligned intervals from fixed acoustic descriptors, with recording-local context."""

import argparse
import time
from pathlib import Path
import numpy as np
from cache11 import CACHE, index
from halfgrid import counts, locations
from tables11 import compressed, cp_features
from data17 import make_features

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def layout(p, size):
    if size not in (1, 2):
        raise ValueError("use one or two half-seconds")
    files = index(p)["files"]
    lengths = counts(files) - size + 1
    g, pos = locations(lengths)
    a, b = np.asarray([f[2:] for f in files]).T
    left = 2 * a[g]
    stop = 2 * b[g]
    return g, left + 25 * pos, left, stop


def cues(a, eff, repeat):
    raw = a[:, :252]
    streams = [raw[:, j : j + 20] for j in (0, 20, 40, 80, 120)] + [eff[:, :20]]
    x = np.stack(streams)
    z = x.mean(axis=0)
    d = x[:, :, :8].max(2)
    cp = raw[:, 160:169]
    mn = (raw[:, 169:207] + raw[:, 207:245]) * 0.5
    selected = np.column_stack(
        [
            compressed(z),
            d.std(0),
            d.max(0),
            d.min(0),
            z[:, 0],
            z[:, 1],
            z[:, 5],
            z[:, 6],
            z[:, 8:10],
            z[:, 13:18].max(1),
            cp[:, ::3].mean(1),
            cp[:, 1::3].mean(1),
            cp[:, 2::3].mean(1),
            mn[:, 2:9].max(1),
            mn[:, 9:14].max(1),
            repeat[:, [7, 13, 14, 23, 29, 30, 39, 45, 46]],
        ]
    )
    flat = np.column_stack(
        [*streams, cp_features(cp), mn, raw[:, 249:252], repeat[:, 7:]]
    )
    return selected, flat


def chunk(x, v, r, rows, lo, hi):
    # Gather 40ms frames on 20ms cells. An odd start divides one 40ms frame in half.
    cells = np.clip(rows, lo[:, None], hi[:, None] - 1)
    idx = cells // 2
    first, last = idx.min(), idx.max() + 1
    a = x[first:last].astype("f")
    core, full = cues(a, v[first:last].astype("f"), r[first:last].astype("f"))
    acoustic = a[:, 252:364].reshape(-1, 2, 2, 28)
    spectrum = a[:, 364:428].reshape(-1, 2, 32)
    energy = acoustic.mean(2)
    energy[:, :, 0] = acoustic[:, :, :, 0].max(2)
    onset = np.column_stack([energy.reshape(-1, 28), spectrum.reshape(-1, 32)])
    # central interval plus the immediate audible neighbourhood.
    idx -= first
    local = idx[:, 15:-15]
    t = core[idx]
    c = t[:, 15:-15]
    m = c.max(1)
    s = c.mean(1)
    left = t[:, :15].max(1)
    right = t[:, -15:].max(1)
    outside = np.maximum(left, right)
    raw = full[local]
    e = onset[cells - first * 2]
    ec = e[:, 15:-15]
    flank = np.maximum(e[:, :15, :12].max(1), e[:, -15:, :12].max(1))
    d = np.column_stack(
        [
            m,
            s,
            c.std(1),
            c[:, 5:-5].max(1),
            c[:, :5].max(1),
            c[:, -5:].max(1),
            outside,
            m - outside,
            np.minimum(left, right),
            c[:, 0] - left,
            c[:, -1] - right,
            c[:, :5].mean(1) - t[:, 10:15].mean(1),
            c[:, -5:].mean(1) - t[:, -15:-10].mean(1),
            raw.max(1),
            raw.mean(1),
            ec.mean(1),
            ec.max(1),
            ec.std(1),
            ec[:, :, :12].max(1) - flank,
            ec[:, :4, :12].mean(1),
            ec[:, -4:, :12].mean(1),
        ]
    )
    return d, m


def features(p, size):
    path = CACHE / p / ("grid21_" + str(size) + ".npy")
    g, start, lo, hi = layout(p, size)
    if not path.is_file():
        x = make_features(p)
        v, r = [
            np.load(CACHE / p / (k + ".npy"), mmap_mode="r")
            for k in ("eff18", "repeat18")
        ]
        if not len(x) == len(v) == len(r):
            raise ValueError("incomplete frames")
        batch = 192
        d = []
        m = []
        for i in range(0, len(g), batch):
            s = slice(i, i + batch)
            rows = start[s, None] + np.arange(-15, 25 * size + 15)
            a, b = chunk(x, v, r, rows, lo[s], hi[s])
            d.append(a.astype("f2"))
            m.append(b)
        v = np.concatenate(m)
        st = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        mx = np.maximum.reduceat(v, st, axis=0)[g]
        u = (np.add.reduceat(v, st, axis=0) / np.bincount(g)[:, None])[g]
        nxt = np.minimum(np.arange(len(v)) + 1, st[g] + np.bincount(g)[g] - 1)
        prev = np.maximum(np.arange(len(v)) - 1, st[g])
        ext = np.column_stack(
            [mx, u, mx - v, np.minimum(v[nxt], v[prev]), np.maximum(v[nxt], v[prev])]
        )
        arr = np.column_stack([np.concatenate(d), ext.astype("f2")])
        if not np.isfinite(arr).all():
            raise ValueError("overflow")
        tmp = path.with_suffix(".part.npy")
        np.save(tmp, arr)
        tmp.replace(path)
    a = np.load(path, mmap_mode="r")
    if len(a) != len(g):
        raise ValueError("stale cache")
    return a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--size", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()
    for size in args.size:
        for p in args.parts:
            t = time.time()
            print(
                p,
                size,
                features(p, size).shape,
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
