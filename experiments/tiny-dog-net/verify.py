"""Verify checksums, independence, and recompute INT8 test metrics without audio."""

import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
from common import MODELS, RESULTS, ROOT, score


def main():
    rows = list(csv.DictReader((RESULTS / "windows.csv").open()))
    ids = defaultdict(set)
    for r in rows:
        ids[r["group"]].add(r["split"])
    assert all(len(a) == 1 for a in ids.values())
    split = json.loads((RESULTS / "selection.json").read_text())
    outputs = np.load(RESULTS / "test_outputs.npz")
    test = [i for i, r in enumerate(rows) if r["split"] == "-1"]
    assert np.array_equal(test, outputs["windows"])
    b = np.array([int(rows[i]["breed"]) for i in test])
    y = np.array([int(rows[i]["dog"]) for i in test])
    for n, m in json.loads((RESULTS / "metrics.json").read_text()).items():
        raw = (MODELS / (n + ".tflite")).read_bytes()
        assert len(raw) == m["bytes"] and hashlib.sha256(raw).hexdigest() == m["sha256"]
        s, z = m["output"]
        out = (outputs[n].astype("f") - z) * s
        calculated = score(out, b, y, m["validation"]["threshold"])
        assert calculated == m["test"], (n, calculated)
        if n == split["chosen"]:
            assert (ROOT / "esp32/main/dog.tflite").read_bytes() == raw
        print(n, len(raw), calculated["f1"], calculated["top1"])
    replay = RESULTS / "replay.txt"
    if replay.is_file():
        tests = replay.read_text().splitlines()
        assert len(tests) == 20
        for line in tests:
            i, err, out = line.split()
            idx = test.index(int(i.split("=")[1]))
            observed = np.array([int(q) for q in out.split("=")[1].split(",")])
            expected = outputs[split["chosen"]][idx]
            assert np.max(np.abs(expected - observed)) == 0
    print("OK", split["chosen"], len(test), "test windows")


if __name__ == "__main__":
    main()
