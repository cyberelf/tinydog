"""Matched tree controls for frozen sound-to-text and internal representations."""

import argparse

from check27 import settings
from compare21 import describe
from contrast58 import features
from learner14 import BASE, HOUSE
from model58 import MODELS, RES, ROOT
from record16 import Record
from record24 import add
from trees27 import apply as apply_tree
from trees27 import train
from uncertainty19 import run

BRANCHES = {
    "b58": ("valid", ["strong"]),
    "w58": ("cal", ["room"]),
    "w58more": ("cal", HOUSE),
}
OPTS = {"extension": features, "dest": RES, "weights": MODELS}


def configs(b):
    p, parts = BRANCHES[b]
    out = {}
    for tag, mix in (
        ("direct", False),
        ("semantic", False),
        ("raw", False),
        ("local", False),
        ("full", False),
        ("plus", True),
        ("combined", True),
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
            "view": {"plus": "semantic", "combined": "full"}.get(tag, tag),
        }
    return out


def apply(p, key):
    return apply_tree(p, key, **OPTS)


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["joint"] = v["plus"] + v["combined"]
    if b != "w58":
        v["ref"] = [b[0] + "24_ref"]
    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        todo.extend(
            (p, b + "_direct_single", b + "_" + k + "_single")
            for k in ["semantic", "raw", "local", "full"]
        )
        if b != "w58":
            todo.append((p, b + "_ref_single", b + "_plus_single"))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals58")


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
