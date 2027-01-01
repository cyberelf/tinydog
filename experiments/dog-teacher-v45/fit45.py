"""Matched tree controls for acoustic context duration and agreement."""

import argparse

from check27 import settings
from compare21 import describe
from contrast45 import MODELS, RES, ROOT, features
from learner14 import BASE, HOUSE
from record16 import Record
from record24 import add
from trees27 import apply as apply_tree
from trees27 import train
from uncertainty19 import run

BRANCHES = {
    "b45": ("valid", ["strong"]),
    "w45": ("cal", ["room"]),
    "w45more": ("cal", HOUSE),
}
OPTS = {"extension": features, "dest": RES, "weights": MODELS}


def configs(b):
    p, parts = BRANCHES[b]
    out = {}
    for tag, mix in (
        ("native", False),
        ("one", False),
        ("wide", False),
        ("both", False),
        ("delta", False),
        ("plus", True),
        ("hybrid", True),
    ):
        out[tag] = {
            "key": b + "_" + tag,
            "tree": "lgb",
            "vocal": p == "valid",
            "parts": parts,
            "cols": BASE,
            "mode": "full",
            "target": "broad",
            "mix": mix,
            "view": "delta" if tag == "plus" else tag,
        }
    return out


def apply(p, key):
    return apply_tree(p, key, **OPTS)


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["joint"] = v["plus"] + v["hybrid"]
    if b != "w45":
        v["ref"] = [b[0] + "24_ref"]
    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        todo.extend(
            (p, b + "_native_single", b + "_" + k + "_single")
            for k in ["one", "wide", "delta"]
        )
        if b != "w45":
            todo.append((p, b + "_ref_single", b + "_plus_single"))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals45")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=[*BRANCHES, "record"])
    ap.add_argument("--mode", choices=["train", "check", "all"], default="all")
    args = ap.parse_args()
    for b in args.steps:
        if b == "record":
            verify()
            continue
        p, _ = BRANCHES[b]
        if args.mode != "check":
            for c in configs(b).values():
                train(c, **OPTS)
        if args.mode != "train":
            describe(p, b, options(b), *settings(p), dest=RES)
