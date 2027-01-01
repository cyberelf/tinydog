"""Verify all weak-mask counts, calibration splits and reported decisions."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(ROOT.parent / ("v91" if (ROOT.parent / "v91").exists() else "dog-teacher-v91")),
)
from verify91 import SIZES, load, rows

RES = ROOT / "results"


def verify():
    recipes = ["source", "play", "added", "all", "merged", "hard"]
    for r in recipes:
        for seed in [9203, 9209]:
            d = load(RES / f"{r}_{seed}.json")
            weak = r not in ("source", "play")
            play = r not in ("source", "added")
            if (
                d["timed"] != 94896 + 14933 * play
                or d["windows"] - d["timed"] != 20893 * weak
            ):
                raise ValueError("window mask")
            if (
                d["sequences"] != 5601 + 801 * play + 1478 * weak
                or d["unobserved_bags"] != 4
            ):
                raise ValueError("bag supervision")
            if d["batch_error"] > 1.0e-4 or len(d["loss"]) != 13:
                raise ValueError("fit")
    count = 0
    for name, members in [("control", recipes[:2]), ("full", recipes)]:
        d = load(RES / f"{name}_results92.json")
        c = load(RES / f"{name}_cuts92.json")
        if set(d) != set(SIZES):
            raise ValueError("development")
        for p, metrics in d.items():
            if set(c[p]) != {*members, "mean"} or len(metrics) != 1 + 8 * (
                len(members) + 1
            ):
                raise ValueError("recipes")
            for k, v in c[p].items():
                if len(v["held_out"]) != (15 if p == "valid" else 5):
                    raise ValueError("calibration")
                if p == "weak" and v["held_out"] != c["cal"][k]["held_out"]:
                    raise ValueError("weak clip timing leakage")
            count += rows(p, metrics)
    print("V92 verified", count, "sets of decisions")


if __name__ == "__main__":
    verify()
