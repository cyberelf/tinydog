"""Check the published rolling decisions without private audio or model scores."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
V5 = HERE.parent / "dog-esp32-v5/results"


def rows(name):
    table = {}
    with (DATA / name).open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["profile"], r["split"], int(r["seconds"]), r["rule"])
            assert key not in table, key
            table[key] = r
    return table


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    summary = rows("summary.csv")
    paired = rows("paired.csv")
    models = json.loads((V5 / "frozen.json").read_text())["models"]
    report = json.loads((V5 / "report.json").read_text())
    levels = json.loads((DATA / "levels.json").read_text())
    rules = {"any", "two", "spaced", "three", "peak", "hybrid", "preserve"}
    expected = {
        (model, split, seconds, rule)
        for model in models
        for split in report[model]
        for seconds in (3, 5)
        for rule in (rules if seconds == 3 else rules | {"five"})
    }
    assert summary.keys() == expected
    assert paired.keys() == {k for k in expected if k[1] not in ("cal", "valid")}
    for key, r in summary.items():
        model, split, seconds, rule = key
        tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
        ba = 50 * (tp / (tp + fn) + tn / (tn + fp))
        assert round(ba, 5) == float(r["ba"]), key
        assert int(r["whole"]) == int(r["whole_single"]) + int(r["whole_multi"]), key
        assert int(r["whole"]) <= int(r["covered"]) <= int(r["episodes"]), key
        if rule == "any":
            assert levels[model][str(2 * seconds - 1)]["base"] == models[model]["common"]
            original = report[model][split]["common"]["alarm"]
            for k in ("episodes", "alarms", "empty_alarms", "paired_1s"):
                assert int(r[k]) == original["matched" if k == "paired_1s" else k], key
        if key in paired:
            p = paired[key]
            assert p["ba"] == r["ba"], key
            for ref in ("any", "peak"):
                baseline = summary[model, split, seconds, ref]
                delta = ba - float(baseline["ba"])
                assert abs(delta - float(p["vs_" + ref])) < 0.000011, key
    print(f"V5 post-processing: {len(summary)} results, {len(paired)} paired comparisons OK")


if __name__ == "__main__":
    main()
