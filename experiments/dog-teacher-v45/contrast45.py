"""Compare the same target second with and without surrounding acoustic context."""

import argparse
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from sklearn.metrics import average_precision_score
from tables11 import compressed, context_features, layout, maps

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def data(p, side):
    g, _ = boundaries(p)
    if side == "original":
        files = index(p)["files"]
        g2, a, b = layout(files)
        assert np.array_equal(g, g2)
        row = np.minimum(a[:, None] + np.arange(25), b[:, None] - 1)
        x = maps(p, ["atst"])[0][:, 768:][row]
        emb = None
    else:
        val = np.load(CACHE / p / f"crops45_{side}.npy", mmap_mode="r")
        assert val.shape == (len(g), 2036)
        x = val[:, :500].reshape(-1, 25, 20)
        emb = val[:, 500:]
    assert x.shape == (len(g), 25, 20)
    return x.astype("f"), emb


def raw(p):
    if p not in {"valid", "cal"}:
        raise ValueError(p)
    g, st = boundaries(p)
    keep = usable(p)[g]
    y = truth(p)
    empty = ~np.maximum.reduceat(y, st)[g]
    views = {}
    ref = None
    for a in ("original", 0, 12):
        path = CACHE / p / f"crops45_{a}.npy"
        if a != "original" and not path.exists():
            continue
        x, _ = data(p, a)
        dog = x[:, :, :8].max((1, 2))
        if ref is None:
            ref = dog
        out = views[str(a)] = {}
        out["ap"] = float(average_precision_score(y[keep], dog[keep]))
        out["at_zero"] = report(y[keep], dog[keep] >= 0)
        for k, m in {"dog": y, "other": ~y & ~empty, "empty": empty}.items():
            z = m & keep
            out[k] = {
                "n": int(z.sum()),
                "median": float(np.median(dog[z])),
                "median_diff": float(np.median(dog[z] - ref[z])),
                "up": int(((dog[z] >= 0) & (ref[z] < 0)).sum()),
                "down": int(((dog[z] < 0) & (ref[z] >= 0)).sum()),
            }
        print(
            p,
            a,
            "AP",
            round(out["ap"] * 100, 3),
            "TP FP FN",
            *[out["at_zero"][k] for k in ("tp", "fp", "fn")],
            "gained/lost",
            [(k, out[k]["up"], out[k]["down"]) for k in ("dog", "other", "empty")],
        )
        if p == "cal":
            for i in (307, 128):
                v = g == i
                print(i, np.round(dog[v], 2), np.flatnonzero(y[v]))
    if len(views) == 3:
        save(views, RES / (p + "_contrast.json"))


def summarize(x, g):
    pk = x.max(1)
    code = compressed(pk)
    dog = x[:, :, :8].max(2)
    f = np.column_stack(
        [
            pk,
            x.mean(1),
            x.std(1),
            x[:, 3:-3].max(1),
            x[:, :4].max(1),
            x[:, -4:].max(1),
            dog.reshape(-1, 5, 5).max(2),
            code,
            context_features(code, g),
        ]
    )
    return f, code


def features(p, view):
    g, _ = boundaries(p)
    names = {
        "native": ["original"],
        "one": [0],
        "wide": [12],
        "both": [0, 12],
        "delta": ["original", 0, 12],
        "hybrid": ["original", 0, 12],
    }[view]
    out = []
    prior = []
    for a in names:
        x, emb = data(p, a)
        f, code = summarize(x, g)
        out.append(f)
        if view == "hybrid" and a == 0:
            out.append(emb[:, :768])
        for last in prior:
            out.append(
                np.column_stack(
                    [code - last, np.minimum(code, last), np.maximum(code, last)]
                )
            )
        prior.append(code)
    return np.column_stack(out).astype("f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["cal", "valid"])
    for p in ap.parse_args().parts:
        raw(p)
