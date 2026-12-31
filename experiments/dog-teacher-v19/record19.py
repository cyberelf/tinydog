"""Recreate fold-level decisions additive to, or independent of, the gates."""

import numpy as np
from aggregate14 import FILE, TIME, TIMES, evaluate, fold_data
from files19 import ROOT
from gated15 import PRESENCE, REFERENCE
from policies19 import plain
from record16 import Record
from voicegate13 import estimate


def run():
    out = Record(ROOT)
    fields = fold_data()
    for suffix in ("ref", "review", "agree", "core", "play", "near", "near_ref"):
        key = "w19_" + suffix
        voice = "b19_" + suffix
        bank = {}
        estimate(PRESENCE, REFERENCE + [voice], capture=bank)
        out.put(
            "valid",
            voice,
            bank["conditional_soft"].mean(0),
            ["compare19_valid", suffix, "record", "estimate", "oof"],
        )
        bank = {}
        evaluate(FILE, TIME + TIMES["full"] + [key], fields, capture=bank)
        z, t, _ = bank["conditional_bounded"]
        for p, q in [("cal", z), ("weak", np.maximum.reduceat(t, fields[5]))]:
            out.put(p, key + "_added", q, ["compare19_cal", suffix, "record", p])
        _, z, t = plain(key, fields)
        bank = {}
        evaluate(FILE, [key], fields, capture=bank)
        bank["plain"] = (z, t, None)
        for k in ["plain", "conditional_bounded", "near_guard"]:
            z, t, _ = bank[k]
            for p, q in [("cal", z), ("weak", np.maximum.reduceat(t, fields[5]))]:
                out.put(p, key + "_" + k, q, ["policies19", key, k, p])
    out.finish()


if __name__ == "__main__":
    run()
