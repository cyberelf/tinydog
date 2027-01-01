"""Strict grouped scoring for auxiliary classification experiments."""

import argparse

from compare21 import describe
from data53 import RES, ROOT
from net53 import MODES
from record16 import Record
from record24 import add
from uncertainty19 import run


def cases():
    out = {}
    for p, branch, name, keys in [
        ("cal", "w53", "home53", MODES),
        ("valid", "b53", "voice53", ["base", "separate", "transfer"]),
    ]:
        v = {k: [branch + "_" + k] for k in keys}
        v["all"] = [branch + "_" + k for k in keys]
        out[name] = (p, v)
    return out


def verify():
    obj = Record(ROOT)
    pairs = []
    for name, (p, v) in cases().items():
        add(obj, p, name, v)
        for a, b in [("base", k) for k in v if k not in ("base", "all")]:
            pairs.append((p, name + "_" + a + "_single", name + "_" + b + "_single"))
        pairs.append((p, name + "_baseline", name + "_all"))
    obj.finish()
    run(ROOT, pairs, "intervals53")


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
