"""Recompute precision and recall from released development counts without audio."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SIZES = {
    "valid": (200, 115, 1903, 908),
    "cal": (587, 77, 11093, 851),
    "weak": (1201, 191, 22462, None),
    "anonymous72": (666, 80, 12556, 1069),
}


def load(path):
    return json.loads(path.read_text())


def check(m, total, positive):
    t, f, n = (m[k] for k in ("tp", "fp", "fn"))
    if not (t + n == positive and min(t, n, f) >= 0 and f + positive <= total):
        raise ValueError("denominator")
    p = t / max(t + f, 1)
    r = t / positive
    for k, x in [("precision", p), ("recall", r), ("f1", 2 * t / (t + f + positive))]:
        if not math.isclose(m[k], x, abs_tol=1.0e-10):
            raise ValueError(k)
    if bool(m["achieved"]) != (min(p, r) >= 0.95):
        raise ValueError("target")


def rows(part, metrics):
    n, y, w, k = SIZES[part]
    for name, d in metrics.items():
        check(d["files"], n, y)
        if not d["files"]["fp"] <= d["empty_fp"] <= w:
            raise ValueError("empty file")
        if k is not None:
            check(d["windows"], w, k)
            if d["empty_fp"] > d["windows"]["fp"]:
                raise ValueError("false windows")
        elif "windows" in d:
            raise ValueError("weak clip timing")
    return len(metrics)


def verify():
    keys = ("yam", "hidden", "ced", "eat", "aves", "wide")
    for name in keys:
        v = load(RES / f"{name}91.json")
        for target, total, groups in [("all", 1478, 547), ("cat", 571, 210)]:
            a = v[target]
            if a["clips"] != total or a["uploaders"] != groups:
                raise ValueError("training counts")
            check(a["metrics"], total, 373)
    count = 0
    for key, k in [("fast", 2), ("four", 4), ("medium", 5), ("full", 6)]:
        view = load(RES / f"{key}91.json")
        if set(view) != set(SIZES):
            raise ValueError("development")
        for p, d in view.items():
            if set(d["direct"]) != {*keys[:k], "ensemble"}:
                raise ValueError("view set")
            for v in d["direct"].values():
                check(v["raw"], *SIZES[p][:2])
            if len(d["results"]) != 1 + 8 * (k + 1):
                raise ValueError("number of rules")
            count += rows(p, d["results"])
    print("V91 verified", count, "sets of decisions")


if __name__ == "__main__":
    verify()
