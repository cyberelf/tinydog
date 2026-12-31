"""Recreate out-of-fold decisions from all saved development evidence."""

import csv
import json

import numpy as np
from aggregate14 import evaluate, fold_data
from fit12 import boundaries
from learn13 import truth
from voicegate13 import estimate

from domain14 import RES


def records(name):
    return json.loads((RES / (name + ".json")).read_text())


def export(p, g, y, pred, keep):
    ids = np.flatnonzero(keep)
    assert len(ids) and np.isfinite(pred[keep]).all()
    prev = None
    row = -1
    with (RES / (p + "_fold14.csv")).open("w") as fp:
        out = csv.writer(fp, lineterminator="\n")
        out.writerow(["recording", "step", "actual", "decision"])
        for i in ids:
            if g[i] != prev:
                step = 0
                row += 1
                prev = g[i]
            out.writerow([row, step, int(y[i]), int(pred[i] >= 0)])
            step += 1
    print(p, row + 1, len(ids), int(y[keep].sum()), flush=True)


def main():
    q = records("minimal14")
    assert q["primary"] == "timing_conditional_bounded" and q["linked_folds"]
    fields = fold_data()
    cy, wy, y, g, h, ss, fc, fw = fields
    held = {}
    opts = evaluate(q["scene_inputs"], q["timing_inputs"], fields, held)
    assert opts["conditional_bounded"] == q["rules"][q["primary"]]
    z, t, _ = held["conditional_bounded"]
    export("cal", g, y, z, fc[g] >= 0)
    export("weak", np.arange(len(wy)), wy, np.maximum.reduceat(t, ss), fw >= 0)
    r = records("check200")
    expected = r["options"][r["primary"]]
    rule = expected["rule"]
    bank = {}
    actual = estimate(rule["scene"], rule["local"], capture=bank)
    assert actual["conditional_soft"] == expected
    v = truth("valid")
    export(
        "valid",
        boundaries("valid")[0],
        v,
        bank["conditional_soft"].mean(0),
        np.ones(len(v), bool),
    )


if __name__ == "__main__":
    main()
