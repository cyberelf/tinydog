"""Quantized temporal head and calibration on the two development groups."""

import json
import os
import sys
from pathlib import Path

import numpy as np

T = Path(os.environ["T"])


def load(name):
    return json.loads((T / f"{name}.json").read_text())


def params(name):
    cfg = load(name)
    assert cfg["future"] == 0
    q = load(name + "_io")
    assert q["output"][1] == -128
    z = np.load(T / f"{name}.npz")
    scale = z["post.weight"] / np.sqrt(z["post.running_var"] + 1.0e-4)
    fc = z["read.weight"] * scale[:, None]
    bias = z["post.bias"] - z["post.running_mean"] * scale

    # Row-wise quantization, int32 accumulation, affine scale per hidden unit.
    def quant(w):
        a = np.maximum(abs(w).max(1) / 127, 1e-8)
        return np.rint(w / a[:, None]).astype("i1"), a

    w, a = quant(fc)
    w2, b = quant(z["head.weight"])
    return {
        "w": w,
        "alpha": a * q["output"][0],
        "bias": bias,
        "w2": w2,
        "scale": b,
        "b2": z["head.bias"],
    }


def input_features(hidden, ids, n):
    k = np.arange(len(ids))[:, None]
    ix = k - n + np.arange(n)[None, :]
    ix = np.where(ix < 0, k, ix)
    ix = np.where(ids[ix] == ids[:, None], ix, k)
    z = hidden.astype("i") + 128
    history = (z.sum(1) + 3) // 6
    return np.hstack(
        [z.reshape(len(ids), -1), history[ix].reshape(len(ids), -1)]
    ).astype("u1")


def final(x, t):
    # Compare these float32 reference scores to the int32 C++ dot product in grade90.
    v = x.astype("f") @ t["w"].astype("f").T
    h = np.maximum(v * t["alpha"] + t["bias"], 0)
    out = (h @ t["w2"].astype("f").T) * t["scale"] + t["b2"]
    return 0.7 * out[:, 0] + 0.30 * (
        0.75 * out[:, 1:].max(1) + 0.25 * out[:, 1:].mean(1)
    )


def counts(y, z):
    tp = int(np.sum(y & z))
    fp = int(np.sum(~y & z))
    fn = int(np.sum(y & ~z))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(np.sum(~y & ~z)),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def metrics(y, values, cuts):
    o = np.argsort(values)
    n = np.searchsorted(values[o], cuts)
    p = y.sum()
    tp = p - np.r_[0, np.cumsum(y[o])][n]
    pr = tp / np.maximum(1, len(y) - n)
    rec = tp / p
    f = 2 * tp / (p + len(y) - n)
    return np.minimum(pr, rec), f


def pair_select(out):
    cuts = np.arange(-400, 401, dtype="f") / 100
    a, b = [metrics(y, z, cuts) for y, z in out.values()]
    objective = 0.75 * np.minimum(a[0], b[0]) + 0.125 * (a[1] + b[1])
    k = int(np.argmax(objective))
    c = float(cuts[k])
    separate = [float(cuts[np.argmax(0.75 * m + 0.25 * f)]) for m, f in (a, b)]
    return c, separate


def numbers(d):
    return " ".join("%.2f" % (100 * d[k]) for k in ("precision", "recall", "f1"))


def calibrate(name):
    cfg = load(name)
    par = params(name)
    out = {}
    for p in ["valid", "cal"]:
        d = np.load(T / f"{p}_labels.npz")
        h = np.load(T / f"{name}_{p}_emb.npz")
        assert h["sha"].item() == load(name + "_io")["sha256"]
        out[p] = (
            d["y"][:, 0].astype(bool),
            final(input_features(h["emb"], d["ids"], cfg["past"]), par),
        )
    common, separate = pair_select(out)
    print(name, "common", common, separate)
    res = {"common": common, "cuts": dict(zip(out, separate)), "metrics": {}}
    for (p, (y, z)), s in zip(out.items(), separate):
        a = counts(y, z >= common)
        b = counts(y, z >= s)
        res["metrics"][p] = {"common": a, "preset": b}
        print(p, numbers(a), numbers(b))
    (T / f"{name}_choice.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        calibrate(name)
