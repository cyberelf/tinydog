"""Ablate masking neighbouring audio at the input."""

import sys

from fit12 import EXTENDED, fit


def train(p, keys):
    name = "isolate12_" + keys
    s = "both" if len(keys.split("_")) == 2 else keys
    if p == "strong":
        fit(
            dict(
                name="b12_cut_" + s,
                parts=[p],
                mode="full",
                dev=["valid"],
                cols=[*EXTENDED, "skill12", name],
            )
        )
        fit(
            dict(
                name="b12_small_" + s,
                parts=[p],
                mode="full",
                dev=["valid"],
                cols=["semantic12", name],
            )
        )
    elif p == "room":
        fit(dict(name="w12_cut_" + s, parts=[p], mode="full", cols=[*EXTENDED, name]))
        fit(
            dict(
                name="w12_small_" + s,
                parts=[p],
                mode="conditional",
                cols=["basic", "semantic12", name],
            )
        )
    else:
        raise ValueError(p)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        train(p, sys.argv[1])
