"""Recompute the development decisions and verify paired scores and firmware."""

import math
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D.parent / "dog-esp32-v1"), str(D / "tools")]
import check as v1
from layout3 import BUDGETS, DEEP, WIDTHS, readout_bytes


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    dev = v1.read("development", D)
    lock = v1.read("frozen", D)
    runs = dev["runs"]
    winners = {}
    channels = {}
    assert len(runs) == 2 * len(BUDGETS)

    def rank(name):
        return runs[name]["mean_f1"], -runs[name]["config"]["model_bytes"]

    for b in BUDGETS:
        eligible = []
        for tag, widths in (("stream", WIDTHS), ("deep", DEEP)):
            name = tag + str(b)
            r = runs[name]
            cfg = r["config"]
            h, units = widths[b][-2:]
            assert tuple(cfg["widths"]) == widths[b] and cfg["hidden"] == h
            assert (cfg["budget"], cfg["planes"], cfg["past"], cfg["future"]) == (
                b,
                2,
                6,
                0,
            )
            assert cfg["cache_bytes"] == 3 * h and cfg["conv_macs"] > 0
            assert cfg["model_bytes"] == r["tflite"] + readout_bytes(h, units)
            assert 0 < r["best"]["epoch"] <= cfg["epochs"]
            scores = []
            for p in ("valid", "cal"):
                _, n, y, _ = v1.COVERAGE[p]
                ft = r["best"][p]
                v1.check_counts({**ft, "tn": n - y - ft["fp"]}, n)
                m = r["int8"]["metrics"][p]["common"]
                v1.check_counts(m, n)
                assert m["tp"] + m["fn"] == y
                scores.append(m["f1"])
            assert r["mean_f1"] == sum(scores) / 2
            if cfg["model_bytes"] <= b * 1024:
                eligible.append(name)
        key = f"k{b}"
        winners[key] = max(eligible, key=rank)
        channels[key] = runs[winners[key]]["config"]["hidden"]
    primary = max(winners, key=lambda key: rank(winners[key]))
    assert winners == dev["models"] and primary == dev["primary"]
    v1.main(
        D,
        reserved_kib=dict.fromkeys(winners, 72),
        primary=primary,
        expected={k: set(v1.COVERAGE) for k in winners},
        channels=channels,
    )
    resources = v1.read("resources", D)
    pcm = v1.read("pcm", D)
    assert set(pcm) == set(winners)
    for key, name in winners.items():
        row = lock["models"][key]
        assert row["name"] == name
        assert all(row[k] == v for k, v in runs[name]["int8"].items())
        assert resources[key]["model"] == runs[name]["config"]["model_bytes"]
        assert resources[key]["tflite"] == runs[name]["tflite"]
        assert set(pcm[key]) == {"valid", "cal"}
        for item in pcm[key].values():
            assert (
                item["files"] == 10
                and item["windows"] > 0
                and item["decision_errors"] == 0
            )
            assert 0 <= item["max_difference"] < 5e-5
    ref = v1.read("report", D.parent / "dog-esp32-v2")["compact"]
    new = v1.read("report", D)
    paired = v1.read("paired", D)
    assert paired["reference"] == "v2/compact" and paired["replicates"] == 10000
    for field, base in (("delta_f1_pp", ref), ("vs_k256_pp", new["k256"])):
        assert set(paired[field]) == {"fresh", "test", "anonymous72"}
        for p, rows in paired[field].items():
            assert set(rows) == set(winners)
            for key, row in rows.items():
                diff = (
                    new[key][p]["common"]["windows"]["f1"]
                    - base[p]["common"]["windows"]["f1"]
                )
                assert math.isclose(row["estimate"], 100 * diff, abs_tol=1e-10)
                assert row["lo"] <= row["estimate"] <= row["hi"]
                assert row["groups"] == v1.COVERAGE[p][-1]
    print("V3 budgets, selection, PCM and paired replay checks OK")


if __name__ == "__main__":
    main()
