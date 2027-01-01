"""Compare each locked V4 run with the same controls over identical source groups."""

import json
import sys
from pathlib import Path

from paired import compare, groups


def paired(directory):
    new = groups(4, directory)
    out = {}
    for label, source, key in [
        ("v2_compact", groups(2), "compact"),
        ("v3_k64", groups(3), "k64"),
        ("continued", new, "control"),
        ("mined", new, "mined"),
        ("soft", new, "soft"),
        ("transfer", new, "transfer"),
        ("both", new, "both"),
    ]:
        before = {k: source[key, k[1]] for k in new}
        delta = compare(before, new)
        out[label] = delta["delta_f1_pp"]
    return {
        "seed": delta["seed"],
        "replicates": delta["replicates"],
        "delta_f1_pp": out,
    }


if __name__ == "__main__":
    directory = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "results"
    )
    print(json.dumps(paired(directory), indent=2))
