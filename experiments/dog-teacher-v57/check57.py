"""Strict grouped scoring for paired half-second experiments."""

import argparse

from compare21 import describe
from edge57 import RES, ROOT
from fit57 import CASES
from record16 import Record
from record24 import add
from uncertainty19 import run


def cases():
    out = {}
    for p, branch, name in [("cal", "w57", "home57"), ("valid", "b57", "voice57")]:
        keys = CASES
        v = {k: [branch + "_" + k] for k in keys}
        v["all"] = [
            branch + "_" + k
            for k in ("scores_joint", "edge_joint", "inside_joint", "binary")
        ]
        out[name] = (p, v)
    return out


def verify():
    obj = Record(ROOT)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for a, b in [
            ("binary", "edge_local"),
            ("scores_joint", "edge_joint"),
            ("edge_joint", "inside_joint"),
            *((s + "_local", s + "_joint") for s in ("edge", "scores", "inside")),
        ]:
            pairs.append((p, name + "_" + a + "_single", name + "_" + b + "_single"))
        pairs.append((p, name + "_baseline", name + "_all"))
    obj.finish()
    run(ROOT, pairs, "intervals57")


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
