"""Compare time-local, full and contextual features from the independent SED model."""

import argparse

from assets70 import MODELS, RES, ROOT
from check27 import settings
from compare21 import describe
from domestic70 import features
from learner14 import BASE, HOUSE
from record16 import Record
from record24 import add
from trees27 import apply as apply_tree
from trees27 import train
from uncertainty19 import run

BRANCHES = {
    "b70": ("valid", ["strong"]),
    "w70": ("cal", ["room"]),
    "w70more": ("cal", HOUSE),
}
OPTS = {"extension": features, "dest": RES, "weights": MODELS}


def configs(b):
    p, parts = BRANCHES[b]
    out = {}
    for tag, mix in (
        ("single", False),
        ("shape", False),
        ("dog", False),
        ("all", False),
        ("context", False),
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
            "view": {"plus": "all", "combined": "context"}.get(tag, tag),
        }
    return out


def apply(p, key):
    return apply_tree(p, key, **OPTS)


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["joint"] = v["plus"] + v["combined"]
    if b != "w70":
        v["ref"] = [b[0] + "24_ref"]
    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        todo.extend(
            (p, b + "_single_single", b + "_" + k + "_single")
            for k in ["shape", "dog", "all", "context"]
        )
        if b != "w70":
            todo.append((p, b + "_ref_single", b + "_plus_single"))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals70")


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
