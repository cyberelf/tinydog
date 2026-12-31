"""Separate validation and calibration thresholds. Never read either historical test here."""

import math
from functools import lru_cache

from groups import part
from metrics import choose
from prepare6 import index
from runtime import cal_labels


@lru_cache
def labels():
    return part("valid")["y"], cal_labels(index("cal"))


def assess(va, ca, pr):
    y, z = labels()
    a, b = choose(va, y), choose(ca, z)
    t = math.ceil(a["threshold"])
    u = math.ceil(b["threshold"])
    score = (
        0.50 * a["balanced"] + 0.15 * a["ap"] + 0.25 * b["balanced"] + 0.10 * b["ap"]
    )
    return {
        "threshold": t,
        "home_threshold": u,
        "valid": a,
        "cal": b,
        "utility": score,
        "probes": pr.tolist(),
        "passed": bool(pr.max() < min(t, u)),
    }


def tier_sort(rows):
    # Accept a maximum of .001 utility loss in favor of a measured smaller binary.
    live = [v for v in rows if v["passed"]]
    while live:
        high = max(v["utility"] for v in live)
        band = [v for v in live if v["utility"] >= high - 0.001]
        yield sorted(band, key=lambda v: -v["utility"])
        live = [v for v in live if v["utility"] < high - 0.001]
