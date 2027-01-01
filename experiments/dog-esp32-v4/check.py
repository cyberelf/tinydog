"""Verify all V4 controls, grouped counts, model costs and paired comparisons offline."""

import math
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path[:0] = [
    str(D.parent / "dog-esp32-v1"),
    str(D / "tools"),
    str(D.parent / "dog-esp32-v3/tools"),
]
import check as v1
from design4 import EPOCHS, PARTS, RECIPES, SEED, STEPS
from layout3 import DEEP, readout_bytes


def read(name):
    return v1.read(name, D)


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    dev, lock = read("development"), read("frozen")
    runs = dev["runs"]
    assert dev["models"] == {key: key for key in RECIPES}
    assert set(runs) == set(RECIPES)
    for ver, key in ((2, "compact"), (3, "k64")):
        model = v1.read("frozen", D.parent / f"dog-esp32-v{ver}")["models"][key]
        assert dev["weights"][key] == model["sha256"][model["name"] + ".npz"]
    primary = max(RECIPES, key=lambda k: runs[k]["mean_f1"])
    assert dev["primary"] == primary
    v1.main(
        D,
        reserved_kib=dict.fromkeys(runs, 72),
        primary=primary,
        expected={k: set(v1.COVERAGE) for k in runs},
        channels=dict.fromkeys(runs, 32),
    )
    records = read("mining")
    assert set(records) == set(PARTS)
    assert sum(d["windows"] for d in records.values()) == 79594
    for p, d in records.items():
        assert 0 <= d["files"] <= d["hard"] == d["eligible"] // 8 <= d["windows"] // 8
        assert bool(d["eligible"]) == (p.removesuffix("4000") in ("room", "weak"))
    overlay = read("mixtures")
    assert set(overlay) == {"strong", "strong4000"}
    for p, d in overlay.items():
        assert d["windows"] == records[p]["windows"] and d["files"] == 1268
        assert d["background_files"] == 440
    baseline = v1.read("resources", D.parent / "dog-esp32-v3")["k64"]
    costs, pcm = read("resources"), read("pcm")
    assert set(pcm) == set(runs)
    for key, r in runs.items():
        c = r["config"]
        assert (c["feature"], c["multiplier"], c["soft"]) == RECIPES[key]
        assert tuple(c["widths"]) == DEEP[64] and (c["past"], c["future"]) == (6, 0)
        assert c["base"] == "V3/k64" and c["v98"] == 0.14
        assert (c["epochs"], c["steps"], c["seed"]) == (EPOCHS, STEPS, SEED)
        assert 1 <= r["best"]["epoch"] <= EPOCHS
        assert (
            c["model_bytes"]
            == r["tflite"] + readout_bytes(32, 40)
            == costs[key]["model"]
            == baseline["model"]
            <= 64 * 1024
        )
        assert c["conv_macs"] == 1532928 and c["cache_bytes"] == 96
        row = lock["models"][key]
        assert row["name"] == key and all(row[k] == v for k, v in r["int8"].items())
        assert set(pcm[key]) == {"valid", "cal"}
        assert (
            r["mean_f1"] == sum(m["common"]["f1"] for m in row["metrics"].values()) / 2
        )
        for p, v in pcm[key].items():
            assert (
                v["files"] == 10
                and v["decision_errors"] == 0
                and v["max_difference"] < 5e-5
            )
            assert v["windows"] == {"valid": 124, "cal": 188}[p]
            v1.check_counts(r["best"]["common"][p], v1.COVERAGE[p][1])
    repeats = read("repeat")
    assert set(repeats) == {str(SEED + 1), str(SEED + 2)}
    for trials in repeats.values():
        assert set(trials) == {"control", primary}
        for row in trials.values():
            assert 1 <= row["epoch"] <= EPOCHS and -4 <= row["threshold"] <= 4
            assert set(row["metrics"]) == {"valid", "cal"}
            for p, m in row["metrics"].items():
                _, n, y, _ = v1.COVERAGE[p]
                v1.check_counts(m, n)
                assert m["tp"] + m["fn"] == y
    paired = read("paired")
    report = read("report")
    bases = {
        "v2_compact": v1.read("report", D.parent / "dog-esp32-v2")["compact"],
        "v3_k64": v1.read("report", D.parent / "dog-esp32-v3")["k64"],
        "continued": report["control"],
        "mined": report["mined"],
        "soft": report["soft"],
        "transfer": report["transfer"],
        "both": report["both"],
    }
    assert paired["replicates"] == 10000 and set(paired["delta_f1_pp"]) == set(bases)
    for name, ref in bases.items():
        data = paired["delta_f1_pp"][name]
        assert set(data) == {"test", "fresh", "anonymous72"}
        for p, rows in data.items():
            assert set(rows) == set(runs)
            for key, row in rows.items():
                diff = (
                    report[key][p]["common"]["windows"]["f1"]
                    - ref[p]["common"]["windows"]["f1"]
                )
                assert math.isclose(row["estimate"], diff * 100, abs_tol=1e-10)
                assert (
                    row["groups"] == v1.COVERAGE[p][-1]
                    and row["lo"] <= row["estimate"] <= row["hi"]
                )
    print("V4 controls, selection, training sources, PCM and paired replays OK")


if __name__ == "__main__":
    main()
