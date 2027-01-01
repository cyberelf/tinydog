"""Replay entire development recordings through native PCM -> Micro -> readout."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from prepare import WORK as T
from prepare import clips, load


def verify(bundle):
    results = {}
    for key, r in load(T / "frozen.json")["models"].items():
        folder = bundle / "profiles" / key
        column = {"voice": "voice", "home": "home"}.get(key, "dog")
        threshold = {"voice": r["cuts"]["valid"], "home": r["cuts"]["cal"]}.get(
            column, r["common"]
        )
        result = {}
        header = (folder / "params.hpp").read_text().splitlines()
        limits = {
            row.split()[1]: int(row.split()[2])
            for row in header
            if row.startswith("#define TINYDOG_")
        }
        for p in ("valid", "cal"):
            path = T / f"{r['name']}_scores_{p}.npy"
            if not path.exists():
                continue
            scores = np.load(path)
            lab = np.load(T / f"{p}_labels.npz")
            ids = lab["ids"]
            first = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
            pos = np.maximum.reduceat(lab["y"][:, 0] > 0, first)
            selected = set(
                ids[first[np.r_[np.flatnonzero(pos)[:5], np.flatnonzero(~pos)[:5]]]]
            )
            assert len(selected) == 10
            windows = 0
            gap = 0.0
            for i, raw in enumerate(clips(p)):
                if i not in selected:
                    continue
                selected.remove(i)
                ref = scores[ids == i]
                args = [
                    folder / "tinydog-macos-arm64",
                    folder / "dog.tflite",
                    str(limits.get("TINYDOG_PERSISTENT_KIB", 60) * 1024),
                    str(limits.get("TINYDOG_WORK_KIB", 104) * 1024),
                ]
                c = subprocess.run(
                    args, input=raw.tobytes(), capture_output=True, check=True
                )
                rows = list(csv.DictReader(c.stdout.decode().splitlines()))
                z = np.array([float(u["score"]) for u in rows])
                assert len(ref) == len(rows)
                assert [float(u["start_s"]) for u in rows] == (
                    np.arange(len(ref)) / 2
                ).tolist()
                assert np.array_equal([int(u[column]) for u in rows], ref >= threshold)
                gap = max(gap, float(np.abs(z - ref).max()))
                windows += len(rows)
                if not selected:
                    break
            assert not selected and gap < 5e-5, (key, p, gap)
            result[p] = {
                "files": 10,
                "windows": windows,
                "max_difference": gap,
                "decision_errors": 0,
            }
        results[key] = result
    return results


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]).resolve()), indent=2))
