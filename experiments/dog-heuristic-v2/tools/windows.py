"""Materialize the exact 1 s feature vectors used by the generated C code."""

import numpy as np
from dsp import expressions, lib, neighbours, predict, ptr


def compact(x, config):
    f = x.reshape(-1, 80)
    mats = [f[:, config["direct"]]]
    if config["expr"]:
        mats.append(expressions(f, config["expr"]))
    return np.ascontiguousarray(np.column_stack(mats))


def pooled(f, r):
    assert (
        len(f) == (r[-1] + 1) * 25
        and r.dtype == np.int32
        and r.min() >= 1
        and f.dtype == np.uint8
    )
    w = np.empty((len(r), 4 * f.shape[1]), dtype="u1")
    lib().pool_all(ptr(f), f.shape[1], ptr(r), len(r), ptr(w))
    return w


def describe(z, r):
    q = np.clip(128 + (z >> 3), 0, 255).astype("u1")
    a = np.empty((len(r), 16), dtype="u1")
    assert len(q) == (r[-1] + 1) * 25 and r.dtype == np.int32 and r.min() >= 1
    lib().summarize_all(ptr(q), ptr(r), len(r), ptr(a))
    return a


def evaluate(x, r, cfg):
    if cfg["type"] == "formula":
        v = expressions(x.reshape(-1, 80), [cfg["tree"]]).reshape(-1, 25).max(1)
        return np.maximum(v[r - 1], v[r]).astype("i")
    f = compact(x, cfg)
    v = pooled(f, r)
    if cfg.get("frame"):
        z = predict(
            neighbours(f) if cfg.get("expand") else f,
            np.array(cfg["frame"], dtype="u1"),
            cfg["fd"],
        )
        v = np.column_stack([v, describe(z, r)])
    score = predict(v, np.array(cfg["window"], dtype="u1"), cfg["wd"])
    # Reject silent, steady and isolated click probes using level range and mean lag strength.
    n = f.shape[1]
    score[(v[:, 0] <= 4) | (v[:, 3 * n + 1] < 2)] = -32768
    return score
