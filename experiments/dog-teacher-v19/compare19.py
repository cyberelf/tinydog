"""Contrast adding the independent play sessions with its matched training-only control."""

import argparse
import check18
from files19 import RES


def compare(p):
    if p not in ("valid", "cal"):
        raise ValueError("dev only")
    check18.RES = RES
    prefix = "b19_" if p == "valid" else "w19_"
    items = {
        k: [prefix + k]
        for k in ("ref", "near_ref", "review", "agree", "near", "core", "play")
    }
    check18.paired(p, items, "compare19_" + p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["valid", "cal"])
    compare(ap.parse_args().part)
