"""Validate all historical development window totals and interval estimates without audio."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def folder(i):
    return next(
        p
        for p in (ROOT.parent / f"v{i}", ROOT.parent / f"dog-teacher-v{i}")
        if p.is_dir()
    )


sys.path.insert(0, str(folder(72)))
from count72 import check as prior
from count72 import confusion, numbers


def eq(a, b):
    if not math.isclose(a, b, rel_tol=0.0, abs_tol=2e-14):
        raise ValueError("point")


def recount(v):
    src = folder(v) / "results"

    def get(k):
        return json.loads((src / f"{k}{v}.json").read_text())

    rows = json.loads((folder(72) / "results/anonymous72.json").read_text())
    rows = [r for r in rows if r["keep"]]
    truth = "".join(r["truth"] for r in rows)
    frames = get("decisions")
    metrics = get("metrics")
    table = metrics["models"]
    if len(rows) != len(frames) or any(set(r) != set(table) for r in frames):
        raise ValueError("dimension")
    baseline = numbers(*confusion("".join(r["home68"] for r in rows), truth))
    for name, stats in table.items():
        if any(
            len(z[name]) != len(r["truth"]) for z, r in zip(frames, rows, strict=True)
        ):
            raise ValueError("clock")
        pred = "".join(z[name] for z in frames)
        if numbers(*confusion(pred, truth)) != stats["metrics"]:
            raise ValueError("mismatch")
        if (
            v == 78
            and name in ("a", "b")
            and pred != "".join(r["home67" if name == "a" else "home68"] for r in rows)
        ):
            raise ValueError("fixed")
        if "by_seed" in stats:
            a = stats["by_seed"]
            if (
                len(a) != len(metrics["seeds"])
                or sum(b["passed"] for b in a) != stats["passing"]
            ):
                raise ValueError("folds")
            for r in a:
                if (
                    r != numbers(*(r[k] for k in ["tp", "fp", "fn", "tn"]))
                    or r["tp"] + r["fn"] != 1069
                    or r["tn"] + r["fp"] != 11487
                ):
                    raise ValueError("totals")
    for k, values in get("paired").items():
        if (
            values["groups"] != len({r["group"] for r in rows})
            or values["draws"] != 20000
        ):
            raise ValueError("groups")
        for key in ["precision", "recall", "f1"]:
            z = table[k]["metrics"][key]
            eq(z, values["absolute"][key]["value"])
            eq(z - baseline[key], values["vs_base"][key]["value"])
            for part in ["absolute", "vs_base"]:
                b = values[part][key]
                if not -1 <= b["low"] <= b["high"] <= 1:
                    raise ValueError("interval")
    print(
        v,
        metrics["primary"],
        table[metrics["primary"]]["metrics"],
        len(table),
        "checked",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", type=int, nargs="+", default=[78])
    prior()
    for version in ap.parse_args().versions:
        recount(version)
