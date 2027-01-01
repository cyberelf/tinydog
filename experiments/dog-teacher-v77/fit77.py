"""Fit primarily on classifier outputs from source-disjoint V55 folds."""

import argparse
import time

import numpy as np
from grid55 import assemble, build, read
from learning import save
from source55 import FAMILIES

from tails77 import MODELS, RES, STORE, fit, proof

BRANCHES = {"b77": ("b55", ["valid"], 0.05), "w77": ("w55", ["cal", "weak"], 0.005)}
SETTINGS = {
    "control": (0.6, 0.0, 1.0),
    "light": (0.6, 0.006, 1.0),
    "focus": (0.6, 0.022, 1.0),
    "high": (0.6, 0.065, 1.0),
    "wide": (1.0, 0.022, 1.0),
    "tight": (0.35, 0.022, 1.0),
    "rare": (0.6, 0.022, 0.5),
    "tolerant": (0.6, 0.022, 2.0),
}


def view(x, a, n, mode):
    raw = build(x, a, n)
    if mode == "simple":
        return raw["scores"].astype("d")
    if mode == "shape":
        return raw["shape"].astype("d")
    raise ValueError(mode)


def standard(x, m, sd):
    return ((x - m) / sd).clip(-5.0, 5.0)


def train(key):
    base, parts, tail = BRANCHES[key]
    x, a, n, y, _, w = assemble(FAMILIES[base], base)
    test = {p: read(p, base) for p in parts}
    scores = {p: {} for p in parts}
    summary = {}
    for mode in ["simple", "shape"]:
        u = view(x, a, n, mode)
        m = u.mean(0)
        s = u.std(0).clip(0.05)
        v = standard(u, m, s)
        dev = {p: standard(view(*r, mode), m, s) for p, r in test.items()}
        start = None
        for k, (t, r, scale) in SETTINGS.items():
            name = mode + "_" + k
            b, rec = fit(v, y, w, tail * scale, t, r, start)
            if k == "control":
                start = b
            np.savez(MODELS / (key + "_" + name + ".npz"), m=m, sd=s, theta=b)
            summary[name] = dict(tail=tail * scale, temperature=t, strength=r, **rec)
            for p, j in dev.items():
                scores[p][name] = j @ b[1:] + b[0]
            print(
                key,
                name,
                round(rec["gap"], 4),
                rec["steps"],
                rec["converged"],
                time.strftime("%T"),
                flush=True,
            )
    for p, rows in scores.items():
        for mode in ["simple", "shape"]:
            rows[mode + "_bag"] = np.mean(
                [
                    rows[mode + "_" + k]
                    for k in ("light", "focus", "wide", "tight", "rare", "tolerant")
                ],
                axis=0,
            )
        if not all(np.isfinite(q).all() for q in rows.values()):
            raise ValueError("nonfinite")
        np.savez(STORE / (p + ".npz"), **rows)
    save(summary, RES / (key + "_fit.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", choices=BRANCHES)
    for p in (RES, MODELS, STORE):
        p.mkdir(exist_ok=True)
    save(proof(), RES / "proof77.json")
    for job in ap.parse_args().jobs:
        train(job)
