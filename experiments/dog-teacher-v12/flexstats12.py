"""Score frozen prompt detection and train an additive classifier on development data."""

import sys

from cache11 import index
from fit12 import EXTENDED, RES, fit, lab
from flex12 import SETS, track
from learning import display, save, stats
from prompts12 import WORDS
from tables11 import dense_features


def check(p, key="flex12"):
    if p not in ("cal", "valid"):
        raise ValueError("development only")
    gold = lab(p, "broad")
    x = track(p, key).astype("f")
    peaks = dense_features(x, index(p)["files"])[:, : len(SETS[key])]
    out = {}
    for n, i in enumerate(SETS[key]):
        name = WORDS[i]
        out[name] = stats(peaks[:, n], gold)
        display(name + " " + p, out[name])
    for n in [2, 6]:
        v = stats(peaks[:, :n].max(1), gold)
        display(f"{p} max{n}", v)
        out["combined_" + str(n)] = v
    save(out, RES / (key + "_" + p + "_direct.json"))


def train(p):
    if p == "strong":
        fit(
            dict(
                name="b12_flex",
                parts=["strong"],
                mode="full",
                dev=["valid"],
                cols=EXTENDED + ["skill12", "flex12window"],
            )
        )
        fit(
            dict(
                name="b12_prompt",
                parts=["strong"],
                mode="full",
                dev=["valid"],
                cols=["flex12window", "semantic12", "basic"],
            )
        )
    elif p == "room":
        fit(
            dict(
                name="w12_flex",
                parts=["room"],
                mode="full",
                cols=EXTENDED + ["flex12window"],
            )
        )
        fit(
            dict(
                name="s12_flex",
                parts=["room"],
                mode="full",
                target="dog",
                cols=["scene12", "flex12scene"],
            )
        )
    else:
        raise ValueError(p)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        if part in ("valid", "cal"):
            check(part)
        else:
            train(part)
