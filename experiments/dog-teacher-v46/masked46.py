"""Use target-only and removed-target evidence with unmodified long-context scores."""

import argparse

import numpy as np
from cache11 import CACHE
from clean14 import usable
from context46 import DIM, RES
from contrast45 import summarize
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from sklearn.metrics import average_precision_score


def signals(p, tag):
    data = np.load(CACHE / p / ("context46_" + tag + ".npy"), mmap_mode="r").astype("f")
    if data.shape != (len(boundaries(p)[0]), DIM):
        raise ValueError("grid")
    return data[:, :500].reshape(-1, 25, 20), data[:, 500:].reshape(-1, 4, 20)


def compact(x):
    return np.column_stack(
        [
            x[:, :8].max(1),
            x[:, 1:4].max(1),
            x[:, 4:7].max(1),
            x[:, 7],
            x[:, 10:12].max(1),
            x[:, 12],
        ]
    )


def features(p, name):
    g, st = boundaries(p)
    modes = {
        "reference": ["reference"],
        "solo": ["solo"],
        "rest": ["reference", "rest"],
        "isolate": ["reference", "solo"],
        "mask": ["reference", "solo", "rest"],
    }
    tags = modes["mask" if name == "plus" else name]
    out = []
    prev = []
    for t in tags:
        x, stats = signals(p, t)
        a, frames = summarize(x, g)
        out.append(a)
        out.append(stats.reshape(len(x), -1))
        inside = compact(x.max(1))
        outside = compact(stats[:, 0])
        glob = compact(stats[:, 2])
        diff = np.column_stack([frames, glob, outside, inside - outside])
        for d in prev:
            out.append(diff - d)
        prev.append(diff)
        out.append(np.maximum.reduceat(inside, st)[g] - inside)
    return np.column_stack(out)


def measure(p):
    if p not in ("valid", "cal"):
        raise ValueError(p)
    g, st = boundaries(p)
    y = truth(p)
    ok = usable(p)[g]
    files = ~np.maximum.reduceat(y, st)[g]
    z = {}
    for tag in ("reference", "solo", "rest"):
        x, stats = signals(p, tag)
        z[tag] = x[:, :, :8].max((1, 2))
        z[tag + "_max"] = stats[:, 2, :8].max(1)
    z["drop"] = z["reference_max"] - z["rest_max"]
    z["target_drop"] = z["reference"] - z["rest"]
    z["average"] = (z["reference"] + z["solo"]) / 2
    out = {}
    for k, v in z.items():
        r = report(y[ok], v[ok] >= 0)
        s = float(average_precision_score(y[ok], v[ok]))
        r["ap"] = s
        r["median"] = {
            a: float(np.median(v[b & ok]))
            for a, b in {
                "positive": y,
                "other": (~y) & ~files,
                "negative": files,
            }.items()
        }
        print(
            p,
            k,
            "AP",
            round(s * 100, 3),
            "tp fp fn",
            r["tp"],
            r["fp"],
            r["fn"],
            "median",
            np.round(list(r["median"].values()), 3),
        )
        if p == "cal":
            print("307", k, np.round(v[(g == 307) & y], 3))
        out[k] = r
    save(out, RES / (p + "_effects46.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        measure(p)
