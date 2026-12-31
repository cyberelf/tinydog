"""Predefined comparisons for AVES2 and AudioSet tag transfer."""

import argparse

from learn13 import ALL, BASE, HOUSE, train
from probe13 import train as probe


def fit(label, source, extra, subset="broad", style="full", dev=None):
    train(
        dict(
            name=label,
            parts=source,
            cols=extra,
            style=style,
            target=subset,
            dev=dev or ["cal", "weak"],
        )
    )


def run(p):
    if p == "home":
        for target in ("dog", "cat"):
            probe(
                "sv13_aud_" + target,
                ["room"],
                ["aves13_cls", "aves13_scene", "eat13_cls"],
                target,
            )
        fit("s13_aves", ["room"], ["scene12", "aves13_scene", "eat13_scene"], "dog")
        fit("w13_aves", ["room"], BASE + ["aves13_local"])
    elif p == "strong":
        fit("b13_aves", ["strong"], BASE + ["aves13_local"], dev=["valid"])
        fit(
            "b13_fauna",
            ["strong"],
            ["basic", "skill12", "aves13_local", "eat13_local"],
            dev=["valid"],
        )
    elif p == "animal":
        source = ["room", "animal"]
        fit("s13_zoo", source, ["scene12", "aves13_scene", "eat13_scene"], "dog")
        fit("w13_zoo", source, ["basic", "additional", "aves13_local"], style="near")
    elif p == "all":
        fit("s13_hybrid", HOUSE, ["scene12", "aves13_scene", "eat13_scene"], "dog")
        fit(
            "s13_hycat",
            HOUSE,
            ["scene12", "aves13_scene", "eat13_scene"],
            "cat",
            "species",
        )
        fit(
            "w13_hybrid",
            HOUSE,
            ["basic", "additional", "aves13_local", "eat13_local"],
            style="near",
        )
    elif p == "background":
        fit("s13_full", ALL, ["scene12", "aves13_scene", "eat13_scene"], "dog")
        fit(
            "s13_fullcat",
            ALL,
            ["scene12", "aves13_scene", "eat13_scene"],
            "cat",
            "species",
        )
    else:
        raise ValueError(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    for p in a.parts:
        run(p)
