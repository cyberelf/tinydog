"""Offline package, disjointness and per-window prediction verification."""

import json

import numpy as np

from data import ROOT, R, read, verify_groups
from evaluate3 import check, thresholds
from inference import digest, offline
from metrics import report
from prior import index_neighbours
from third import neighbourhood


def main():
    cfg = check()
    cuts = thresholds(cfg)
    verify_groups()
    info = json.loads((R / "graded.json").read_text())
    assert info["metrics"] == digest(R / "metrics.json") and info[
        "predictions"
    ] == digest(R / "predictions.json")
    assert (
        info["time_utc"]
        >= json.loads((R / "predictions.json").read_text())["created_utc"]
    )
    grouped = {}
    hashes = set()
    old = {r["path"].split("+")[1] for r in read("sources.csv") if "+" in r["path"]}
    old.update(p[:11] for p in np.load(ROOT / "v2/desed_raw.npz")["paths"])
    for f in read("partitions.csv"):
        v = f["video"]
        assert grouped.setdefault(v, f["split"]) == f["split"] and v not in old
        assert f["sha256"] not in hashes
        hashes.add(f["sha256"])
    for f in json.loads((R / "extra_sources.json").read_text()):
        v = f["path"][1:12]
        assert v not in grouped and v not in old and f["sha256"] not in hashes
    ix = neighbourhood(index_neighbours(np.array(["abc", "abc", "d", "e", "e", "e"])))
    assert ix[2].tolist() == [-1, -1, -1, -1, 2, -1, -1, -1, -1] and ix[3].tolist() == [
        -1,
        -1,
        -1,
        -1,
        3,
        4,
        5,
        -1,
        -1,
    ]
    stats = json.loads((R / "metrics.json").read_text())
    assert set(stats) == {
        "valid",
        "test",
        "cal",
        "desed",
        "fresh",
        "clips_test",
        "clips_validation",
    }
    calls = 0
    for key, part in stats.items():
        table = read(key + "_windows.csv")
        short = key.startswith("clips")
        raw = dict(np.load(R / (("clips" if short else key) + "_scores.npz")))
        if short:
            mapping = {p: i for i, p in enumerate(raw["paths"])}
            ids = np.array([mapping[r["file"]] for r in table])
        else:
            ids = np.arange(len(table))
        assert list(raw["paths"][ids]) == [r["file"] for r in table]
        assert list(raw["offsets"][ids]) == [int(r["offset"]) for r in table]
        y = np.array([int(r["dog"]) for r in table])
        assert (
            len(y) == part["windows"]
            and y.sum() == part["dog"]
            and len(y) - y.sum() == part["negative"]
        )
        for k, m in part["metrics"].items():
            v = raw[k][ids]
            t = cuts[k]
            np.testing.assert_array_equal(v, np.array([r[k] for r in table], "f"))
            np.testing.assert_array_equal(
                v >= t, np.array([int(r[k + "_hit"]) for r in table])
            )
            for name, value in report(v, y, t).items():
                assert value == m[name], (key, k, name)
                if key in ("valid", "cal") and k.startswith("v3_"):
                    assert value == cfg[k[3:]][key][name]
            if "speech" in table[0]:
                cat = np.array([r["cat"] == "1" for r in table]) & (y == 0)
                voice = np.array([r["speech"] == "1" for r in table]) & (y == 1)
                assert int((v[cat] >= t).sum()) == m["cat_fp"]
                assert int((v[voice] >= t).sum()) == m["dog_speech_tp"]
            calls += len(y)
    print("Verified decisions:", calls, flush=True)
    w = np.random.default_rng(73).normal(0, 0.011, 48000).astype("f")
    for mode in ["single", "context", "wide"]:
        d = np.asarray(list(offline(w, mode)))
        assert np.isfinite(d).all() and np.all(d[:, 0] == np.arange(5) / 2)
        assert np.all((d[:, 1] >= cfg[mode]["threshold"]) == d[:, 2])
        d = np.asarray(list(offline(w[:2400], mode)))
        assert len(d) == 1 and np.isfinite(d).all()
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            h, file = line.split("  ", 1)
            assert digest(ROOT / file) == h, file
    print("All checks passed")


if __name__ == "__main__":
    main()
