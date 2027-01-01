"""Recompute aggregate checks with the same code and coverage as ESP32 V1."""

import math
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "dog-esp32-v1"))
import check as v1


def main():
    v1.main(
        D, reserved_kib={"accuracy": 128, "compact": 108, "voice": 116, "home": 128}
    )
    lock = v1.read("frozen", D)
    runs = v1.read("development", D)["runs"]
    cost = v1.read("cost", D)
    pcm = v1.read("pcm", D)
    resources = v1.read("resources", D)
    paired = v1.read("paired", D)
    old, new = v1.read("report"), v1.read("report", D)
    assert paired["replicates"] == 10000
    assert set(paired["delta_f1_pp"]) == {"test", "fresh", "anonymous72"}
    for part, comparisons in paired["delta_f1_pp"].items():
        assert set(comparisons) == {k for k, v in new.items() if part in v}
        for key, stats in comparisons.items():
            mode = "preset" if key in ("home", "voice") else "common"
            a, b = [v[key][part][mode]["windows"]["f1"] for v in (old, new)]
            assert math.isclose(stats["estimate"], 100 * (b - a), abs_tol=1e-10)
            assert stats["lo"] <= stats["estimate"] <= stats["hi"]
            assert stats["groups"] == v1.COVERAGE[part][-1]
    assert len(runs) == 52 and sum("int8" in row for row in runs.values()) == 18
    for row in runs.values():
        assert row["config"]["future"] == 0
        assert 1 <= row["best"]["epoch"] <= row["epochs"]
        for part in ("valid", "cal"):
            m = row["best"][part]
            _, n, y, _ = v1.COVERAGE[part]
            assert m["tp"] + m["fn"] == y
            v1.check_counts({**m, "tn": n - y - m["fp"]}, n)
    retrain = v1.read("retrain", D)
    assert retrain["same_weights_export_lock_identical"]
    for key, record in lock["models"].items():
        trials = retrain["runs"][key]
        assert set(trials) == {"locked", "repro", "repeat"}
        mode = "preset" if key in ("home", "voice") else "common"
        for trial, run in trials.items():
            assert set(run["metrics"]) == set(pcm[key])
            for part, m in run["metrics"].items():
                _, n, y, _ = v1.COVERAGE[part]
                assert m["tp"] + m["fn"] == y
                v1.check_counts(m, n)
                if trial == "locked":
                    assert m == record["metrics"][part][mode]
        quant = runs[record["name"]]["int8"]
        for field in ("common", "cuts", "metrics"):
            assert quant[field] == record[field]
        for field in ("cache_bytes", "conv_macs"):
            assert quant[field] == cost["v2"][key][field] < cost["v1"][key][field]
        assert quant["tflite"] == resources[key]["tflite"]
        assert resources[key]["model"] < v1.read("resources")[key]["model"]
        assert set(pcm[key]) == v1.EXPECTED[key].intersection(("valid", "cal"))
        for row in pcm[key].values():
            assert row["files"] == 10 and row["windows"] > 0
            assert row["decision_errors"] == 0 and 0 <= row["max_difference"] < 5e-5
    print("ESP32 v2 development, per-hop costs and native PCM checks OK")


if __name__ == "__main__":
    main()
