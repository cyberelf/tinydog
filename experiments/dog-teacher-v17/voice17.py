"""Add new timing heads to a fixed reference with channel-grouped held-out calibration."""

import argparse
import gated15
from strata17 import RES


def compare(name, keys):
    gated15.RES = RES
    for key in keys:
        gated15.SETS[key] = ([], [key])
    gated15.compare(name, keys + ["speech"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    a = ap.parse_args()
    compare(a.name, a.keys)
