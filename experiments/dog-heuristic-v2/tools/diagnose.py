"""Post-grading diagnosis. The test labels never select a deployment threshold."""

import argparse

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from metrics import curve


def limits(z, y):
    # Each group of tied scores must enter the positive predictions together.
    _, p, r, _ = curve(z, y)
    return {
        "distinct_nonempty_decisions": len(p),
        "possible_at_95": bool(np.any((p >= 0.95) & (r >= 0.95))),
        "max_min_precision_recall": float(np.minimum(p, r).max()),
        "max_recall_at_95_precision": float(r[p >= 0.95].max())
        if np.any(p >= 0.95)
        else None,
        "max_precision_at_95_recall": float(p[r >= 0.95].max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    for f, h in loadjson(R / "graded.json")["sha256"].items():
        assert digest(R / f) == h
    tags = loadjson(ROOT / "selection.json")["programs"]
    out = {
        "purpose": "Retrospective feasibility bounds only, no threshold is exported or changed."
    }
    for key in ["valid", "test", "fresh"]:
        with (
            np.load(R / (key + "_scores.npz")) as inputs,
            np.load(R / (key + "_truth.npz")) as truth,
        ):
            out[key] = {k: limits(inputs[k], truth["y"]) for k in tags}
            for k in ["tiny", "micro", "four", "eight"]:
                d = out[key][k]
                print(
                    key,
                    k,
                    d["max_min_precision_recall"],
                    d["max_recall_at_95_precision"],
                    d["max_precision_at_95_recall"],
                )
    if opts.check:
        assert out == loadjson(R / "feasibility.json")
    else:
        dump(R / "feasibility.json", out)


if __name__ == "__main__":
    main()
