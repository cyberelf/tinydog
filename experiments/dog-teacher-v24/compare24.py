"""Compare independent training doses at the same splits and inference points."""

import argparse

from assets24 import RES
from compare21 import describe


def run(p, name, cat):
    prefix = "b" if p == "valid" else "w"
    scene = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    extra = ["b18_chain"] if p == "valid" else []
    if cat:
        variants = {
            k: [prefix + k] for k in ["19_ref", "19_review", "24_cb", "24_cbplay"]
        }
        variants["fixed_and_mixed"] = [prefix + "19_review", prefix + "24_cbplay"]
    else:
        variants = {
            k: [prefix + "24_" + k] for k in ["ref", "light", "half", "solo", "both"]
        }
        variants["mix"] = [prefix + "24_light", prefix + "24_half"]
        variants["joint"] = [prefix + "19_review", prefix + "24_both"]
    describe(p, name, variants, scene, extra, RES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    ap.add_argument("name")
    ap.add_argument("--cat", action="store_true")
    x = ap.parse_args()
    run(x.part, x.name, x.cat)
