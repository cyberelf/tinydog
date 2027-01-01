"""Classify results of text-conditioned extraction alongside the original signal."""

import argparse

from assets69 import MODELS, RES, ROOT
from check27 import settings
from compare21 import describe
from evidence69 import features
from learner14 import BASE
from record16 import Record
from record24 import add
from trees27 import apply as apply_tree
from trees27 import train
from uncertainty19 import run

BRANCHES = {
    "b69": ("valid", ["strong"]),
    "w69": ("cal", ["room"]),
}
OPTS = {"extension": features, "dest": RES, "weights": MODELS}


def configs(b):
    p, parts = BRANCHES[b]
    out = {}
    for tag, mix in (
        ("input", False),
        ("stem", False),
        ("rest", False),
        ("delta", False),
        ("all", False),
        ("context", False),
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
            "view": {"direct": "input", "plus": "context"}.get(tag, tag),
        }
    return out


def apply(p, key):
    return apply_tree(p, key, **OPTS)


def options(b):
    v = {k: [c["key"]] for k, c in configs(b).items()}
    v["joint"] = v["plus"] + v["all"]

    return v


def verify():
    out = Record(ROOT)
    todo = []
    for b, (p, _) in BRANCHES.items():
        add(out, p, b, options(b))
        todo.extend(
            (p, b + "_input_single", b + "_" + k + "_single")
            for k in ["stem", "rest", "all"]
        )
        todo.append((p, b + "_direct_single", b + "_plus_single"))
        todo.append((p, b + "_baseline", b + "_joint"))
    out.finish()
    run(ROOT, todo, "intervals69")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=[*BRANCHES, "record"])
    ap.add_argument("--mode", choices=["train", "check", "all"], default="all")
    ap.add_argument("--defer-weak", action="store_true")
    args = ap.parse_args()
    if args.defer_weak and args.mode != "train":
        ap.error("--defer-weak requires --mode train")
    for b in args.steps:
        if b == "record":
            verify()
            continue
        p, _ = BRANCHES[b]
        if args.mode != "check":
            for c in configs(b).values():
                train(c, delay=args.defer_weak, **OPTS)
        if args.mode != "train":
            if p == "cal":
                for c in configs(b).values():
                    apply("weak", c["key"])
            describe(p, b, options(b), *settings(p), dest=RES)
