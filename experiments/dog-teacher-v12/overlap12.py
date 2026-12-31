"""Quarantined reference ONLY. Its training provenance is insufficient for use as a candidate."""

import json
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from learning import report, stats, training_truth
from scipy.special import logit
from tables11 import dense_features


def raw(part):
    f = index(part)["files"]
    x = np.fromfile(CACHE / part / "canine.bin", dtype="f2").reshape(-1, 1).astype("f")
    assert x.shape[0] == f[-1][-1]
    return dense_features(x, f)[:, 0]


def diagnose():
    cut = float(logit(0.6713))
    dev = stats(raw("valid"), training_truth("valid"))
    out = {
        "eligible": False,
        "reason": "No supervised source split available. All historical vocal test region IDs found in the acoustic index. Not used in any deployment branch.",
        "operating": cut,
        "validation": dev,
        "diagnostics": {},
    }
    for p in ("strong", "valid", "cal"):
        z = raw(p)
        y = training_truth(p)
        out["diagnostics"][p] = dict(
            published_cut=report(y, z >= cut),
            development_cut=report(y, z >= dev["cut"]),
        )
        print(p, *(m for m in out["diagnostics"][p].values()))
    return out


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / "results" / "quarantine.json"
    dest.write_text(json.dumps(diagnose(), indent=2) + "\n")
