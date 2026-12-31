"""Offline integrity, split, decision and threshold checks. Needs only NumPy."""

import csv
import hashlib
import json

import numpy as np
from metrics import choose
from report import ROOT, R, generate, scores


def compare(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for k in actual:
            compare(actual[k], expected[k])
    elif isinstance(actual, (list, float)):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)
    else:
        assert actual == expected


def verify():
    if not __debug__:
        raise RuntimeError("Use Python without -O.")
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            h, name = line.split("  ", 1)
            with (ROOT / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == h, name
    cfg = json.loads((ROOT / "lock.json").read_text())
    for f, h in cfg["hashes"].items():
        assert hashlib.sha256((ROOT / "models" / f).read_bytes()).hexdigest() == h
    with (R / "windows.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (R / "sources.csv").open() as f:
        files = {r["path"]: r for r in csv.DictReader(f)}
    assert len(files) == 1816
    groups = {}
    for r in rows:
        p = r["path"]
        assert (
            files[p]["split"] == r["split"]
            and files[p]["group"] == r["group"] == p.split("/")[1].split("+")[0]
        )
        assert groups.setdefault(r["group"], r["split"]) == r["split"]
    assert len(groups) == 304
    val = dict(np.load(R / "windows_valid.npz"))
    for k in ["single", "context"]:
        m = cfg[k]
        point = choose(scores(val, m["weights"]), val["y"])
        for param in ["threshold", "recall_cut", "tp", "fp", "tn", "fn"]:
            compare(point[param], m[param])
    metrics = generate()
    compare(metrics, json.loads((R / "metrics.json").read_text()))
    with (R / "test_windows.csv").open() as f:
        pred = list(csv.DictReader(f))
    test = dict(np.load(R / "windows_test.npz"))
    assert len(pred) == len(test["y"]) == 3494
    for k in ["single", "context"]:
        z = scores(test, cfg[k]["weights"])
        np.testing.assert_allclose(z, [float(r[k + "_logit"]) for r in pred])
        for mode, field in [("balance", "threshold"), ("recall90", "recall_cut")]:
            np.testing.assert_array_equal(
                z >= cfg[k][field], [int(r[k + "_" + mode]) for r in pred]
            )
    assert np.sum(np.load(R / "alert_test.npz")["y"]) == 227
    print(
        "Checks passed for the weights, 304 distinct channels, validation thresholds, test decisions and reported metrics."
    )


if __name__ == "__main__":
    verify()
