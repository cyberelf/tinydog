"""Channel-disjoint diagnostic for pre-existing vocal experts. Dev labels only."""

from collections import Counter

import numpy as np
from cache11 import index
from combine11 import calibrate
from fit12 import boundaries
from learn13 import read, refs, truth
from learning import save

from domain14 import RES


def summary(p):
    labels = refs(p)
    files = index(p)["files"]
    grid = [e for r in labels for e in r["broad"]]
    print(p, len(labels), Counter(len(r["broad"]) for r in labels).most_common(8))
    print(
        "positive files",
        sum(len(r["broad"]) > 0 for r in labels),
        "endpoints n%, start0",
        np.round(
            np.percentile([100 * (b - a) for a, b in grid], [5, 25, 50, 75, 95]), 2
        ),
        sum(a < 0.01 for a, b in grid),
        sum(
            any(abs(n / 16000 - b) < 0.01 for a, b in r["broad"])
            for r, (_, n, _, _) in zip(labels, files)
        ),
    )
    y = truth(p)
    g, st = boundaries(p)
    print(
        "pos neg empty",
        y.sum(),
        (~y).sum(),
        ((np.bincount(g, weights=y) == 0)[g]).sum(),
        "window counts",
        Counter(np.bincount(g)).most_common(5),
    )
    return y, labels, g, st


def gaps(labels, g, st):
    overlap = np.zeros(len(g))
    dist = np.full(len(g), np.inf)
    for i, r in enumerate(labels):
        j = g == i
        t = (np.flatnonzero(j) - st[i]) * 0.5
        for a, b in r["broad"]:
            d = np.minimum(t + 1, b) - np.maximum(t, a)
            dist[j] = np.minimum(dist[j], -d)
            overlap[j] += np.maximum(0, d)
    return overlap, dist


def vocal(report=True):
    summary("strong")
    y, r, g, st = summary("valid")
    ev = read("avote13")
    cols = ev["options"][ev["primary"]]["rule"]["members"]
    _, z = calibrate("valid", "voice14", cols, keep=False)
    ov, dt = gaps(r, g, st)
    assert ((ov > 0) == y).all()
    fp = (z >= 0) & ~y
    fn = (z < 0) & y
    out = {}
    for k, q, deficit in [("fp", fp, dt), ("fn", fn, ov)]:
        hist = {}
        for upper in [
            0.02,
            0.05,
            0.10,
            0.2,
            0.35,
            0.5,
            0.7,
            0.9,
            1.0,
            2.0,
            3.0,
            99.0,
            np.inf,
        ]:
            m = q & (deficit <= upper)
            hist[str(upper)] = int(m.sum())
        which, count = np.unique(g[q], return_counts=True)
        print(
            k,
            int(q.sum()),
            "files",
            len(which),
            "top",
            sorted(zip(count, which), reverse=True)[:10],
        )
        print("cumulative", hist)
        out[k] = dict(
            n=int(q.sum()),
            files=len(which),
            cumulative=hist,
            confident=int((q & (np.abs(z) > 2)).sum()),
        )
        if report:
            for i in which[count >= 3]:
                ids = np.flatnonzero(g == i)
                print(
                    k,
                    i,
                    r[i]["broad"][:8],
                    "".join(
                        "X" if fp[j] else "o" if fn[j] else "1" if y[j] else "-"
                        for j in ids
                    ),
                )
    save(dict(members=cols, diagnosis=out), RES / "dev_errors14.json")


if __name__ == "__main__":
    vocal()
