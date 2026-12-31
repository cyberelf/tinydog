"""Copy the two archived score sources with no labels, verifying exact window keys."""

import os
from pathlib import Path

import numpy as np
from audio4 import ROOT, digest, loadjson
from prepare6 import index
from support import check_frozen, labels

OLD = ("tiny", "micro", "four", "eight")


def capture(k):
    out = ROOT / "inputs" / ("reference_" + k + ".npz")
    if k in ("test", "fresh"):
        check_frozen()
    if out.exists():
        return
    home = Path(os.environ["DOG_H2"])
    v5 = Path(os.environ["DOG_V5"])
    d = index(k)
    z = {f: d[f] for f in ["paths", "offsets", "groups"]}
    if k == "cal":
        p = home / "results/calibration.npz"
        assert (
            digest(p)
            == loadjson(home / "selection.json")["sha256"]["results/calibration.npz"]
        )
        with np.load(p) as f:
            assert np.array_equal(labels(k), f["truth"])
            for tag in OLD:
                z[tag] = f[tag]
    else:
        h = home / "results" / (k + "_scores.npz")
        assert (
            digest(h)
            == loadjson(home / "results/predictions.json")["parts"][k]["sha256"]
        )
        with np.load(h) as f:
            for t in ("paths", "offsets", "groups"):
                assert np.array_equal(z[t], f[t])
            for tag in OLD:
                z[tag] = f[tag]
        r = v5 / "results"
        a = loadjson(r / "prior.json")
        p = r / f"prior_{k}.npz"
        assert digest(p) == a["scores"][k]
        with np.load(p) as f:
            for t in ("paths", "offsets"):
                assert np.array_equal(z[t], f[t])
            z["v4"] = f["v4_fusion"] >= a["thresholds"]["v4_fusion"]
        b = loadjson(v5 / "selection.json")["primary"]
        p = r / f"{k}_scores.npz"
        assert digest(p) == loadjson(r / "predictions.json")["scores"][k]
        with np.load(p) as f:
            z["v5"] = sum(v * f[t] for t, v in b["weights"].items()) >= b["threshold"]
    np.savez_compressed(out, **z)


def reference(k):
    capture(k)
    z = dict(np.load(ROOT / "inputs" / ("reference_" + k + ".npz")))
    d = index(k)
    for t in ("paths", "offsets", "groups"):
        assert np.array_equal(z[t], d[t])
    return z
