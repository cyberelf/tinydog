"""Controlled target removal with a fixed ten-second input."""

import argparse

from check27 import settings
from compare21 import describe
from context46 import MODELS, RES, ROOT
from learner14 import BASE
from masked46 import features
from record16 import Record
from record24 import add
from trees27 import apply as apply_tree
from trees27 import train
from uncertainty19 import run

BRANCHES = {
    "b46": ("valid", ["strong"]),
    "w46": ("cal", ["room"]),
}
OPTS = {"extension": features, "dest": RES, "weights": MODELS}


def configs(b):
    p, parts = BRANCHES[b]
    out = {}
    for tag, mix in (
        ("reference", False),
        ("solo", False),
        ("rest", False),
        ("isolate", False),
        ("mask", False),
        ("plus", True),
        ("direct", True),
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
            "view": "reference" if tag == "direct" else tag,
        }
    return out


def apply(p, key):
    return apply_tree(p, key, **OPTS)


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["joint"] = v["plus"] + v["mask"]

    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        todo.extend(
            (p, b + "_reference_single", b + "_" + k + "_single")
            for k in ["solo", "rest", "mask"]
        )
        todo.append((p, b + "_direct_single", b + "_plus_single"))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals46")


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
