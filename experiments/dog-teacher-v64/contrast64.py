"""Do the other labels in a query set affect how the same dog sound is ranked?"""

import argparse

import numpy as np
from clean14 import usable
from clock32 import mapping
from encode64 import COUNT, read
from fit12 import boundaries
from learn13 import truth
from learning import save
from model64 import RES
from scipy.ndimage import median_filter
from sklearn.metrics import average_precision_score


def cells():
    # Published hop is 64 ms. Attach the last 16 ms to the final acoustic cell.
    edges = np.arange(COUNT + 1) * 0.064
    edges[-1] = 10.0
    a = 0.5 * np.arange(19)[:, None]
    w = (np.minimum(edges[1:], a + 1.0) - np.maximum(edges[:-1], a)).clip(0.0)
    if not np.allclose(w.sum(1), 1.0):
        raise ValueError("alignment")
    return w.astype("f")


def summary(x, m, smoothed=False):
    s = cells()
    width = x.shape[-1]
    out = np.empty((len(x), 19, 2 * width), "f")
    for i in range(0, len(x), 64):
        z = x[i : i + 64].astype("f")
        if smoothed:
            z = median_filter(z, (1, 7, 1), mode="nearest")
        out[i : i + 64, :, :width] = s @ z
        out[i : i + 64, :, width:] = np.stack([z[:, q > 0].max(1) for q in s], 1)
    return out[m]


def derive(x):
    dog = np.stack([x[..., 0], x[..., 1], x[..., 18], x[..., 11:18].max(-1)], -1)
    cat = x[..., [2, 19]].mean(-1, keepdims=True)
    speech = x[..., [3, 20]].mean(-1, keepdims=True)
    noise = x[..., 4:11].max(-1, keepdims=True)
    return np.concatenate(
        [
            dog,
            dog - cat,
            dog - speech,
            dog - noise,
            dog - dog[..., :1],
            dog - np.maximum(cat, speech),
        ],
        -1,
    )


def features(p, k):
    m = mapping(p).owner[:, ::2]
    x, y = read(p)
    ids = np.nonzero(m)[0]
    if k in ("single", "home", "fine", "dog", "all"):
        a = {
            "single": [0],
            "home": list(range(1, 11)),
            "fine": list(range(11, 21)),
            "dog": [0, 1, 18],
            "all": list(range(21)),
        }[k]
        z = x[:, :, a]
        return np.column_stack([summary(z, m), y[ids][:, a].astype("f")])
    if k == "context":
        return np.column_stack(
            [
                summary(x, m),
                summary(x, m, True),
                summary(derive(x.astype("f")), m),
                y[ids].astype("f"),
                derive(y[ids].astype("f")),
            ]
        )
    raise ValueError(k)


def diagnose(p):
    if p not in ["valid", "cal"]:
        raise ValueError("dev only")
    x, y = read(p)
    x = x.astype("f")
    g, st = boundaries(p)
    m = mapping(p).owner[:, ::2]
    ids = np.nonzero(m)[0]
    active = usable(p)
    present = truth(p, "dog")
    label = truth(p)
    if np.max(ids) >= len(x) or len(ids) != len(g):
        raise ValueError("grid")
    results = {}
    for k, v in (
        ("single", 0),
        ("house", 1),
        ("detail", 18),
        ("bark", 11),
        ("types", slice(11, 18)),
    ):
        a = x[..., v]
        b = y[ids, v]
        if a.ndim == 3:
            a, b = a.max(-1), b.max(-1)
        q = summary(a[..., None], m)
        smooth = summary(a[..., None], m, True)
        t = np.column_stack([q, smooth, b])
        result = {}
        for j, f in enumerate(
            ["average", "peak", "median_average", "median_peak", "whole"]
        ):
            u = t[:, j]
            h = active[g]
            z = h & present[g]
            v = np.maximum.reduceat(u, st)
            result[f] = {
                "ap": float(average_precision_score(label[h], u[h])),
                "positive_file_ap": float(average_precision_score(label[z], u[z])),
                "recording_ap": float(
                    average_precision_score(present[active], v[active])
                ),
            }
        print(
            p, k, "AP", *(round(100 * r["ap"], 2) for r in result.values()), flush=True
        )
        results[k] = result
    save(results, RES / (p + "_probe64.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        diagnose(p)
