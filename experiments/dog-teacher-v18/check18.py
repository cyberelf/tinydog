"""Compare additions on the exact same calibration folds and by reference bout count."""

import argparse
import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from assets18 import RES
from bursts18 import bouts
from clean14 import usable
from cross14 import change
from fit12 import boundaries
from gated15 import REFERENCE, PRESENCE
from learn13 import refs, truth
from learning import report, save
from voicegate13 import estimate


def paired(p, extras, name):
    if p not in {"valid", "cal"}:
        raise ValueError("dev only")
    g, st = boundaries(p)
    y = truth(p)
    use = usable(p)[g]
    n = np.array([bouts(r["broad"]) for r in refs(p)])[g]
    file_flag = n > 0
    ref = None
    out = {}
    for key, more in {"reference": [], **extras}.items():
        bank = {}
        if p == "valid":
            k = "conditional_soft"
            opt = estimate(PRESENCE, REFERENCE + more, capture=bank)[k]
            z = bank[k].mean(0)
            q = opt["estimate"]["oof"]
        else:
            k = "conditional_bounded"
            opt = evaluate(
                FILE, TIME + TIMES["full"] + more, fold_data(), capture=bank
            )[k]
            z = bank[k][0]
            q = opt["cal"]
        assert np.array_equal(np.isfinite(z), use)
        pred = z >= 0
        assert report(y[use], pred[use]) == q
        if ref is None:
            ref = pred
        groups = {}
        for label, u in (
            ("absent", ~file_flag),
            ("one", n == 1),
            ("two", n == 2),
            ("several", n >= 3),
        ):
            m = u & use
            groups[label] = dict(
                score=report(y[m], pred[m]), delta=change(y[m], ref[m], pred[m])
            )
        d = change(y[use], ref[use], pred[use])
        out[key] = dict(style=k, record=opt, change=d, groups=groups)
        print(
            p,
            key,
            "P/R",
            round(q["precision"] * 100, 2),
            round(q["recall"] * 100, 2),
            q["tp"],
            q["fp"],
            q["fn"],
            "FP/FN groups",
            [(r["score"]["fp"], r["score"]["fn"]) for r in groups.values()],
            flush=True,
        )
    save(out, RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("keys", nargs="+")
    a = ap.parse_args()
    extras = {k: [k] for k in a.keys}
    if len(a.keys) > 1:
        extras["combined"] = a.keys
    paired(a.part, extras, a.name)
