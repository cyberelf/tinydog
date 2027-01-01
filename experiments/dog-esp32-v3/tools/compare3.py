"""Recompute group-paired historical changes against the V2 compact baseline."""

import json
import sys
from pathlib import Path

from paired import compare, groups


def paired(directory):
    old, new = groups(2), groups(3, directory)
    a = {key: old["compact", key[1]] for key in new}
    largest = {key: new["k256", key[1]] for key in new}
    return {
        "reference": "v2/compact",
        **compare(a, new),
        "vs_k256_pp": compare(largest, new)["delta_f1_pp"],
    }


if __name__ == "__main__":
    directory = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "results"
    )
    print(json.dumps(paired(directory), indent=2))
