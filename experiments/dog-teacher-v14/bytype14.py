"""Same splits and grouped training cuts for each timing recipe, with per-type counts."""

import argparse

import numpy as np
from aggregate14 import fold_data
from cache11 import index
from error14 import gaps
from fit12 import load
from learn13 import refs
from learning import report, save, threshold
from targets import wins

from domain14 import RES


def sets():
    cy, _, y, g, st2, _, fc, _ = fold_data()
    st = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    r = refs("cal")
    overlap, gap = gaps(r, g, st)
    mask = fc[g] >= 0
    files = index("cal")["files"]
    tags = {
        k: np.concatenate([wins(t[k], x[1]) for t, x in zip(r, files, strict=True)])
        for k in ["bark", "rough", "pant", "speech", "cat"]
    }
    cases = {
        "bark": tags["bark"] & y,
        "rough": tags["rough"] & y,
        "pant": tags["pant"] & y,
        "untyped": y & ~(tags["bark"] | tags["rough"] | tags["pant"]),
        "voice_overlap": tags["speech"] & y,
        "faint_overlap": y & (overlap <= 0.15),
        "under_350ms": y & (overlap <= 0.35),
        "over_350ms": y & (overlap > 0.35),
        "whole_other": ~cy[g],
        "edge_other": ~y & (gap <= 0.5),
        "far_other": ~y & (gap > 0.5) & cy[g],
        "voice_other": ~y & tags["speech"],
        "cat_other": ~y & tags["cat"],
    }
    return fc[g], y, {k: v & mask for k, v in cases.items()}


def summarize(y, q, folds, cases):
    keep = folds >= 0
    m = report(y[keep], q[keep])
    groups = {}
    for name, ref in cases.items():
        groups[name] = dict(
            total=int(ref.sum()),
            positive=int(y[ref].sum()),
            errors=int((q[ref] != y[ref]).sum()),
        )
    print(
        m["tp"],
        m["fp"],
        m["fn"],
        "errors",
        *[v["errors"] for v in groups.values()],
        flush=True,
    )
    return dict(oof=m, groups=groups)


def compare(name, keys):
    folds, y, cases = sets()
    print("sets", *(k + "=" + str(v.sum()) for k, v in cases.items()), flush=True)
    out = {}
    for k in keys:
        z = load("cal", k)
        pred = np.zeros(len(z), bool)
        for f in range(5):
            tr = (folds >= 0) & (folds != f)
            cut = threshold(z[tr], y[tr])[0]
            pred[folds == f] = z[folds == f] >= cut
        print(k, end=" ", flush=True)
        out[k] = summarize(y, pred, folds, cases)
    save(out, RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    a = ap.parse_args()
    compare(a.name, a.keys)
