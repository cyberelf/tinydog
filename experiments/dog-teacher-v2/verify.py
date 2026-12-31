"""Verify stored decisions without downloading the recordings. Exercise both modes from waveform."""

import json

import numpy as np
from data import ROOT, R, read, verify_groups
from dense import grid
from grade import check
from inference import digest, offline
from metrics import report
from prior import index_neighbours


def verify():
    verify_groups()
    cfg = check()
    grade = json.loads((R / "grading.json").read_text())
    manifest = json.loads((R / "prediction_manifest.json").read_text())
    assert cfg["created_utc"] <= manifest["created_utc"] <= grade["graded_utc"]
    assert digest(R / "metrics.json") == grade["metrics_sha256"]
    assert grade["prediction_manifest_sha256"] == digest(R / "prediction_manifest.json")
    assert grade["lock_sha256"] == digest(ROOT / "lock.json")
    metrics = json.loads((R / "metrics.json").read_text())
    assert set(metrics) == {"valid", "test", "desed", "clips_test", "clips_validation"}
    counts = 0
    for key, part in metrics.items():
        table = read(key + "_windows.csv")
        raw = dict(
            np.load(R / (("clips" if key.startswith("clips") else key) + "_raw.npz"))
        )
        paths = raw["paths"]
        if key.startswith("clips"):
            ids = {k: i for i, k in enumerate(paths)}
            ix = np.array([ids[r["file"]] for r in table])
        else:
            ix = np.arange(len(paths))
        assert np.all(paths[ix] == [r["file"] for r in table])
        assert np.all(raw["offsets"][ix] == [int(r["offset_samples"]) for r in table])
        y = np.array([int(r["y"]) for r in table])
        assert (
            len(table) == part["windows"]
            and y.sum() == part["positive"]
            and (~y.astype(bool)).sum() == part["negative"]
        )
        for tag, result in part["metrics"].items():
            model, mode, point = tag.split("_")
            src = model + "_" + mode
            th = (
                cfg["reference"][mode]["threshold"]
                if model == "v1"
                else cfg[mode]["thresholds"][point]
            )
            scores = raw[src][ix]
            np.testing.assert_array_equal(
                scores, np.array([r[src] for r in table], "float32")
            )
            np.testing.assert_array_equal(
                scores >= th, np.array([int(r[tag + "_hit"]) for r in table])
            )
            for k, v in report(scores, y, th).items():
                assert v == result[k], (key, tag, k)
                if key == "valid" and model == "v2":
                    assert v == cfg[mode]["at_threshold"][point][k]
            counts += len(scores)
    print("Predictions and thresholds verified:", counts)
    paths = np.array(["a", "a", "b", "c", "c", "c"])
    np.testing.assert_array_equal(
        index_neighbours(paths),
        [[-1, 0, 1], [0, 1, -1], [-1, 2, -1], [-1, 3, 4], [3, 4, 5], [4, 5, -1]],
    )
    np.testing.assert_array_equal(
        grid(paths)[::2],
        [
            [-1, -1, 0, 1, 2],
            [0, 1, 2, -1, -1],
            [-1, -1, 4, -1, -1],
            [-1, -1, 6, 7, 8],
            [6, 7, 8, 9, 10],
            [8, 9, 10, -1, -1],
        ],
    )
    rng = np.random.default_rng(24)
    a = rng.normal(0, 0.008, 16000 * 3).astype("f")
    for md in ("context", "single"):
        d = np.array(list(offline(a, md)))
        assert np.isfinite(d).all() and np.all(d[:, 0] == np.arange(5) / 2)
        assert np.all((d[:, 1] >= cfg[md]["thresholds"]["recall90"]) == d[:, 2])
        short = np.array(list(offline(a[:4000], md, "quiet")))
        assert len(short) == 1 and np.isfinite(short).all()
    print("Waveform smoke test OK")
    if (ROOT / "SHA256SUMS").exists():
        for l in (ROOT / "SHA256SUMS").read_text().splitlines():
            h, f = l.split("  ", 1)
            assert digest(ROOT / f) == h, f
        print("Package checksums OK")


if __name__ == "__main__":
    verify()
