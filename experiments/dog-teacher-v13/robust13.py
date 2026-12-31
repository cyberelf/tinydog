"""Counterfactual training runs with uncertain negatives down-weighted.
Never write back to the annotation source. The vocal protocol can legitimately
omit panting, so it has a separate hard negative weighting experiment.
"""

import argparse

import numpy as np
from cache11 import CACHE
from learn13 import BASE, HOUSE, SIMPLE, TRAIN, train


def adjust(p, style, y, w):
    if p not in TRAIN:
        raise ValueError(p)
    with np.load(CACHE / p / "uncertain13.npz") as f:
        tiny = f["obvious"]
        more = f["repeat"]
        broad = f["broad"]
    assert not (y & (tiny | more | broad)).any()
    if p == "strong":
        if style == "confuser":
            w[more] *= 2.3
        elif style == "omit":
            w[more] *= 0.16
        else:
            raise ValueError(style)
        return y, w
    if style == "soft":
        w[more | tiny] *= 0.10
    elif style == "wide":
        w[broad | more | tiny] *= 0.08
    elif style == "recover":
        # An explicit pseudo-label control rather than a reference change.
        w[broad | tiny | more] *= 0.18
        y = y.copy()
        y[tiny & more] = True
        w[tiny & more] = 0.45
    elif style == "clip":
        # Keep all original positive windows. Ignore the uncertain negative
        # portion of *only* those clips with a consensus far from the label.
        from fit12 import boundaries

        g, st = boundaries(p)
        hit = np.add.reduceat(more.astype(int), st)[g] >= 4
        w[~y & hit] *= 0.04
    else:
        raise ValueError(style)
    return y, w


def recipes():
    cfg = {}
    for s in ("plain", "soft", "clip", "wide", "recover"):
        for name, parts, cols, style in [
            ("only", ["animal"], BASE, "full"),
            ("near", HOUSE, BASE, "near"),
            ("focus", ["room", "animal"], SIMPLE + ["skill12"], "conditional"),
            ("room", ["room"], BASE, "full"),
        ]:
            k = f"w13_{name}_{s}"
            c = dict(
                name=k,
                cols=cols,
                parts=parts,
                style=style,
                target="broad",
                dev=["cal", "weak", "animaldev"],
            )
            if s != "plain":
                c.update(conflict=s)
            cfg[k] = c
    for s in ("confuser", "omit"):
        name = "b13_" + s
        cfg[name] = dict(
            name=name,
            cols=BASE,
            parts=["strong"],
            dev=["valid"],
            target="broad",
            style="full",
            conflict=s,
        )
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    for key in args.names:
        train(recipes()[key])
