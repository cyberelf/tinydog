"""Compare supervision at fixed splits, including source-specific false positives."""

import argparse
import functools
import operator

from compare21 import describe
from partial26 import RES
from record16 import Record
from record24 import add
from uncertainty19 import run


def recipes():
    out = {}
    for name, base, tags in [
        ("lgb", "w24_ref", ["negative", "hard", "confidence", "soft"]),
        ("cat", "w19_review", ["negative", "hard", "confidence"]),
        ("bag", "w26_bag_base", ["file", "distill", "both"]),
    ]:
        c = {"ref": [base]}
        for tag in tags:
            c[tag] = ["w26_" + name + "_" + tag]
        c["joint"] = functools.reduce(operator.iadd, c.values(), [])
        out[name + "26"] = c
    return out


def verify():
    out = Record(RES.parent)
    items = []
    for name, methods in recipes().items():
        add(out, "cal", name, methods)
        for tag in methods:
            if tag not in ("ref", "joint"):
                items.append(
                    ("cal", name + "_ref_single", name + "_" + tag + "_single")
                )
    out.finish()
    run(RES.parent, items, "intervals26")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("views", nargs="+", choices=[*recipes(), "record"])
    for name in ap.parse_args().views:
        if name == "record":
            verify()
        else:
            describe("cal", name, recipes()[name], dest=RES)
