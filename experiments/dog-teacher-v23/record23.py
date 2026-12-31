"""Check file-disjoint, dog-disjoint play folds and domestic transfer predictions."""

import json

import numpy as np
from compare21 import policy, single
from fit12 import load
from record16 import Record
from trials23 import RES, baseline, extra, labels, score, timeline
from uncertainty19 import run


def verify():
    splits = timeline()
    truth = labels("broad")
    masks = extra()
    ref = baseline()
    for k in ["grid", "added", "rhythm", "old"]:
        for task in ["broad", "pant"]:
            name = k + "_" + task
            path = RES / (name + ".json")
            expected = json.loads(path.read_text())["variants"]
            z = load("play", "cv23_" + name)
            for tag, pred in [
                ("ref", ref),
                ("direct", z),
                ("either", np.maximum(ref, z)),
                ("mix", 0.4 * ref + 0.6 * z),
            ]:
                if score(pred, truth, masks, splits) != expected[tag]:
                    raise ValueError((name, tag))
    print("play replay OK", len(truth), flush=True)


def record():
    verify()
    out = Record(RES.parent)
    name = "transfer23"
    r = json.loads((RES / (name + ".json")).read_text())["results"]
    keys = [k for k in r if k.startswith("w23_")]
    for k in keys + ["together"]:
        base = [name, "results", k]
        z = policy("cal", keys if k == "together" else [k])[0]
        out.put("cal", k, z, base + ["oof"])
        if k in keys:
            out.put("cal", k + "_single", single("cal", k), base + ["single"])
    out.finish()
    run(RES.parent, [("cal", "base", "together")], "intervals23")


if __name__ == "__main__":
    record()
