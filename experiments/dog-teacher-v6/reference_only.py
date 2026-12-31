"""Copy gate and V4 fusion outputs for the pre-specified comparisons, without labels."""

import sys
from pathlib import Path

import numpy as np
from audio4 import ROOT, digest, dump, loadjson


def copy(base):
    folder = ROOT / "reference"
    config = loadjson(folder / "previous.json")
    signatures = loadjson(base / "results/predictions.json")
    assert (
        "gates" in config
        and digest(folder / "previous.json") == signatures["selection"]
    )
    for k in ("test", "fresh"):
        p = base / "results" / (k + "_scores.npz")
        assert digest(p) == signatures["entries"][k]["sha256"]
        with np.load(p) as raw:
            np.savez_compressed(
                folder / (k + ".npz"),
                **{n: raw[n] for n in ["paths", "offsets", "raw", "mel", "v4", "v5"]},
            )
    dump(
        folder / "origin.json",
        {k: digest(base / "results" / (k + "_scores.npz")) for k in ("test", "fresh")},
    )


if __name__ == "__main__":
    copy(Path(sys.argv[1]))
