"""Predeclared ablations for the vocal branch.

Compare on channel-held-out development data. No benchmark score is an
input to either the candidate list or the model-ranking rule.
"""

import argparse

import numpy as np
from combine11 import calibrate
from fit12 import RES
from learning import save
from review12 import BASE, details

BASELINE = BASE + ["t12_de", "b12_wild"]
AUGMENTED = BASELINE + ["b12_control", "b12_dilute", "b12_equal"]
LEAN = [
    "tag_strong",
    "dense_strong_embed",
    "enhanced_strong",
    "b12_edge",
    "t12_cp",
    "t12_de",
]
EXTENSIONS = {
    "temporal": ["shift12_strong"],
    "pseudo": ["b12_equal", "b12_dilute"],
    "stateful": ["bis12_full"],
    "prompt": ["b12_flex", "b12_prompt"],
    "crop": ["b12_cut_atst", "b12_small_atst"],
    "crops": ["b12_cut_both", "b12_small_both"],
}


def candidates(add):
    extra = [s for k in add for s in EXTENSIONS[k]]
    options = {
        "base": BASELINE,
        "lean": LEAN,
        "pseudolabels": AUGMENTED,
        "union": list(dict.fromkeys(AUGMENTED + extra)),
    }
    for k in add:
        options["plus_" + k] = list(dict.fromkeys(BASELINE + EXTENSIONS[k]))
    if extra:
        options["lean_extra"] = LEAN + extra
    return options


def compact(m):
    enabled = [
        (k, w)
        for k, w in zip(m["members"], m["model"]["weight"], strict=True)
        if w != 0
    ]
    return dict(
        kind="blend",
        members=[k for k, w in enabled],
        model=m["model"] | dict(weight=[w for k, w in enabled]),
    )


def rate(v):
    def balance(q):
        return 0.55 * min(q["precision"], q["recall"]) + 0.45 * q["f1"]

    return 0.70 * balance(v["oof"]) + 0.30 * float(
        np.mean([balance(q) for q in v["repeats"]])
    )


def compare(name, add):
    opts = candidates(add)
    rows = {}
    pred = {}
    for k, members in opts.items():
        if len(set(members)) != len(members):
            raise ValueError(k)
        m, z = calibrate("valid", k, members, keep=False)
        rows[k] = dict(estimate=m, rule=compact(m), value=rate(m))
        pred[k] = z
    order = sorted(rows, key=lambda k: -rows[k]["value"])
    best = order[0]
    # A gain below one true-positive window is treated as a tie.
    near = [k for k in order if rows[k]["value"] >= rows[best]["value"] - 0.00055]
    primary = min(near, key=lambda k: len(rows[k]["rule"]["members"]))
    e = details("valid", pred[primary])
    save(
        dict(
            primary=primary,
            order=order,
            selection_metric="development channel cross-fit",
            options=rows,
            errors=e,
        ),
        RES / (name + ".json"),
    )
    print("selected", primary, rows[primary]["estimate"]["oof"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("add", nargs="+", choices=list(EXTENSIONS))
    args = ap.parse_args()
    compare(args.name, args.add)
