"""Record the direct comparison of the grouped vocal model and its WavLM variant."""

import csv
import json

from fit12 import boundaries
from learn13 import truth
from multiview15 import RES
from voicegate13 import estimate


def main():
    table = json.loads((RES / "ttagate15.json").read_text())
    y = truth("valid")
    g, st = boundaries("valid")
    cols = []
    for name in ("reference_conditional_soft", "speech_conditional_soft"):
        spec = table["options"][name]
        rule = spec["rule"]
        bank = {}
        out = estimate(rule["scene"], rule["local"], capture=bank)
        for k, v in out["conditional_soft"].items():
            assert v == spec[k]
        cols.append(bank["conditional_soft"].mean(0) >= 0)
    with (RES / "valid_fold15.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["recording", "step", "actual", "reference", "speech"])
        for i in range(len(y)):
            writer.writerow(
                [g[i], i - st[g[i]], int(y[i]), int(cols[0][i]), int(cols[1][i])]
            )
    print("window changes", int((cols[0] != cols[1]).sum()), flush=True)


if __name__ == "__main__":
    main()
