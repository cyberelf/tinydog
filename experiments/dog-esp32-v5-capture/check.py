"""Reconcile the standalone recorder's outputs against the earlier V5 score replay."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    with (HERE.parent / "dog-esp32-v5-post/results/summary.csv").open() as f:
        rows = {
            (r["split"], r["rule"]): r
            for r in csv.DictReader(f)
            if r["profile"] == "home" and r["seconds"] == "3"
        }
    total = [0, 0, 0]
    for part in ("cal", "fresh", "anonymous72"):
        d = json.loads((DATA / f"{part}-capture.json").read_text())
        assert d["max_score_diff"] == 0
        assert set(d["policies"]) == {"any", "hybrid", "preserve"}
        total[0] += d["recordings"]
        total[1] += d["steps"]
        for name, r in d["policies"].items():
            for k, val in rows[part, name].items():
                if k in r:
                    assert abs(float(val) - r[k]) < 1e-5, (part, name, k)
            assert r["covered"] + r["missed"] == r["episodes"]
            assert r["complete"] == r["whole"] == r["whole_single"] + r["whole_multi"]
            assert (
                r["complete"] + sum(r[k] for k in ("cut_front", "cut_tail", "cut_both"))
                == r["covered"]
            )
            assert r["alerts"] == r["alarms"]
            assert r["saved_recordings"] <= r["files"] <= r["blocks"]
            assert r["samples"] <= min(d["samples"], r["blocks"] * 8000)
            assert r["verified_wavs"] >= 8
            total[2] += r["verified_wavs"]
    device = json.loads((DATA / "device.json").read_text())
    run = device["fixture"]
    assert run["wire_bytes"] == (run["stop_sample"] - run["start_sample"]) * 2 + 20 * 32
    assert run["errors"] == 0
    assert device["image_bytes"] < device["flash_bytes"] - 65536
    assert any("CAPTURE OK" in line for line in device["boot"])
    print(
        f"{total[0]} recordings, {total[1]} scores, {total[2]} WAV checks, V5 and device records OK"
    )


if __name__ == "__main__":
    main()
