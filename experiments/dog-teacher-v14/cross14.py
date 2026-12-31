"""Paired window comparisons with all thresholds trained on disjoint channels."""

import argparse

import numpy as np
from combine11 import calibrate
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import save
from select12 import LEAN, compact, rate
from voicegate13 import COMPACT

from domain14 import RES


def change(y, a, b):
    out = {}
    for k, c in (
        ("incorrect_fp", ~y & ~a & b),
        ("incorrect_fn", y & a & ~b),
        ("fixed_fp", ~y & a & ~b),
        ("fixed_fn", y & ~a & b),
    ):
        out[k] = int(c.sum())
    return out


def cross(key, names):
    y = truth("valid")
    g, st = boundaries("valid")
    overlap, dist = gaps(refs("valid"), g, st)
    result = {}
    choices = {"previous": LEAN, "adapted": COMPACT}
    for k in names:
        choices[k] = [k]
        choices["add_" + k] = LEAN + [k]
    choices["joint"] = LEAN + names
    choices["compact"] = COMPACT + names
    choices["compose"] = names
    for label, cols in choices.items():
        obj, z = calibrate("valid", label, cols, keep=False)
        if label == "previous":
            ref = z >= 0
        shifts = change(y, ref, z >= 0)
        fp = (z >= 0) & ~y
        fn = (z < 0) & y
        q = dict(
            whole_fp=int((fp & np.isinf(dist)).sum()),
            edge_fp=int((fp & (dist <= 0.5)).sum()),
            short_fn=int((fn & (overlap <= 0.35)).sum()),
        )
        print(
            label,
            "gains/loss",
            shifts["fixed_fp"] + shifts["fixed_fn"],
            shifts["incorrect_fp"] + shifts["incorrect_fn"],
            q,
            flush=True,
        )
        result[label] = dict(
            estimate=obj, change=shifts, errors=q, value=rate(obj), rule=compact(obj)
        )
    order = sorted(result, key=lambda k: -result[k]["value"])
    eligible = [
        k for k in order if result[k]["value"] >= result[order[0]]["value"] - 0.00055
    ]
    primary = min(eligible, key=lambda k: len(result[k]["rule"]["members"]))
    print("primary", primary, result[primary]["estimate"]["oof"], flush=True)
    save(dict(order=order, primary=primary, options=result), RES / (key + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("experts", nargs="+")
    a = ap.parse_args()
    cross(a.name, a.experts)
