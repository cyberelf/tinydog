"""Compare local likelihoods, auxiliary predictions and matched gates."""

import argparse

from cells25 import RES
from compare21 import describe
from record16 import Record
from record24 import add
from uncertainty19 import run


def design(p, more=False):
    if p == "valid" and more:
        raise ValueError("household only")
    key = ("b25" if p == "valid" else "w25more" if more else "w25") + "_"
    names = [
        "direct",
        "crf",
        "hazard",
        "crf_mix",
        "hazard_mix",
        "hazard_aux",
        "crf_aux",
    ]
    out = {k: [key + k] for k in names}
    out["boundaries"] = [key + "crf", key + "hazard"]
    out["all"] = [key + "direct", key + "hazard", key + "crf"]
    return out


def compare(p, name, more=False):
    scene = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    extra = ["b18_chain"] if scene else []
    describe(p, name, design(p, more), scene, extra, RES)


def record():
    out = Record(RES.parent)
    items = []
    for p, name, more in [
        ("valid", "voice25", False),
        ("cal", "home25", False),
        ("cal", "more25", True),
    ]:
        add(out, p, name, design(p, more))
        for k in ("hazard", "crf"):
            items.append((p, name + "_direct_single", name + "_" + k + "_single"))
            items.append((p, name + "_baseline", name + "_" + k))
    out.finish()
    run(RES.parent, items, "intervals25")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal", "more", "record"])
    k = ap.parse_args().part
    if k == "record":
        record()
    else:
        compare(
            "cal" if k == "more" else k,
            {"valid": "voice25", "cal": "home25", "more": "more25"}[k],
            k == "more",
        )
