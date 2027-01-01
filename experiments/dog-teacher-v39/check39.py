"""Calibrate by recording group or channel with the same cut rules as V21."""

import argparse

from check27 import parts as group_parts
from compare21 import describe
from record16 import Record
from record24 import add
from source39 import MODES, PARTS, RES
from uncertainty19 import run


def cases():
    table = {}
    for name, branch in zip(["voice39", "home39", "more39"], PARTS, strict=True):
        p = "valid" if PARTS[branch] == ["strong"] else "cal"
        v = {k: [branch + "_" + k] for k in MODES}
        v["all"] = [branch + "_" + k for k in MODES]
        table[name] = (p, v)
    return table


def verify():
    obj = Record(RES.parent)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for k in MODES[1:]:
            pairs.append((p, name + "_raw_single", name + "_" + k + "_single"))
        pairs.append((p, name + "_baseline", name + "_all"))
    obj.finish()
    run(RES.parent, pairs, "intervals39")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="+", choices=[*cases(), "record"])
    for name in a.parse_args().names:
        if name == "record":
            verify()
        else:
            p, v = cases()[name]
            scene = (
                ["v20_" + k for k in ("wav", "yam", "question", "shape")]
                if p == "valid"
                else []
            )
            describe(p, name, v, scene, ["b18_chain"] if scene else [], RES)
            group_parts(p, name, v, RES)
