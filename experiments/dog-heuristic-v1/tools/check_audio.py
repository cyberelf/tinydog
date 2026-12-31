"""Verify host CLI scoring directly from original audio for multiple file lengths."""

from pathlib import Path

import numpy as np
from audio4 import ROOT, R, loadjson
from infer import run


def check():
    meta = loadjson(ROOT / "selection.json")["programs"]
    data = dict(np.load(R / "test_scores.npz"))
    paths, counts = np.unique(data["paths"], return_counts=True)
    for i in (counts.argmin(), np.argsort(counts)[len(counts) // 2], counts.argmax()):
        path = Path(paths[i])
        for tag in ("peak", "micro", "evo_eight"):
            scores, t = run(path, tag)
            assert np.array_equal(scores, data[tag][data["paths"] == str(path)])
            assert t == meta[tag]["threshold"]
            if tag in ("peak", "micro"):
                other, t = run(path, tag, home=True, block=True)
                assert np.array_equal(other, scores)
                assert t == meta[tag]["home_threshold"]
            print(tag, len(scores), "windows matched", flush=True)


if __name__ == "__main__":
    check()
