"""Verify the exact difference between V14 and V15 vocal model decisions."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
PREV = ROOT.parent / "dog-teacher-v14"
sys.path.insert(0, str(PREV))
from replay14 import compare, metric, require


def main():
    q = json.loads((RES / "ttagate15.json").read_text())
    prior = list(csv.reader((PREV / "results/valid_fold14.csv").open()))[1:]
    with (RES / "valid_fold15.csv").open() as f:
        reader = csv.reader(f)
        require(
            next(reader) == ["recording", "step", "actual", "reference", "speech"],
            "schema",
        )
        data = list(reader)
    require([r[:4] for r in data] == prior and len(data) == 1903, "paired rows")
    truth = [int(r[2]) for r in data]
    for j, k in ((3, "reference"), (4, "speech")):
        props = q["options"][k + "_conditional_soft"]
        v = [int(r[j]) for r in data]
        require(all(x in (0, 1) for x in v), k)
        compare(metric(truth, v), props["estimate"]["oof"], "V15 development " + k)
    flips = [r for r in data if r[3] != r[4]]
    require(len(flips) == 1 and flips[0][2:] == ["0", "1", "0"], "change count")
    print("One additional true negative, no other change")


if __name__ == "__main__":
    main()
