"""Strict grouped scoring for recurrent adaptation experiments."""

import argparse

from clock32 import PARTS
from compare21 import describe
from network32 import MODES
from record16 import Record
from record24 import add
from taps32 import RES, ROOT
from uncertainty19 import run


def cases():
    out = {}
    for name, branch in zip(["voice32", "home32", "more32"], PARTS, strict=True):
        p = "valid" if branch == "b32" else "cal"
        v = {k: [branch + "_" + k] for k in MODES}
        v["both_paths"] = v["near"] + v["pool"]
        v["all"] = [branch + "_" + k for k in MODES]
        out[name] = (p, v)
    return out


def verify():
    obj = Record(ROOT)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for a, b in [
            ("fixed", "near"),
            ("near", "pool"),
            ("near", "both"),
            ("cold", "near"),
            ("both", "focus"),
        ]:
            pairs.append((p, name + "_" + a + "_single", name + "_" + b + "_single"))
        pairs.append((p, name + "_baseline", name + "_all"))
    obj.finish()
    run(ROOT, pairs, "intervals32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=[*cases(), "record"])
    for name in parser.parse_args().names:
        if name == "record":
            verify()
        else:
            p, v = cases()[name]
            scene = (
                ["v20_" + k for k in ["wav", "yam", "question", "shape"]]
                if p == "valid"
                else []
            )
            describe(p, name, v, scene, ["b18_chain"] if scene else [], RES)
