"""Re-add dog- and fold-level scores on the independent play experiment."""

import json
from math import isclose
from pathlib import Path


def check():
    folder = Path(__file__).resolve().parent / "results"
    count = 0
    for view in ("old", "grid", "added", "rhythm"):
        for target in ("broad", "pant"):
            name = view + "_" + target
            r = json.loads((folder / (name + ".json")).read_text())
            if r["shape"][0] != 14933 or r["input"] != view or r["target"] != target:
                raise ValueError(name)
            for tag in ("ref", "direct", "either", "mix"):
                data = r["variants"][tag]
                total = data["overall"]
                for group, n in [("folds", 5), ("dogs", 17)]:
                    rows = data[group]
                    if len(rows) != n or sum(x["total"] for x in rows) != r["shape"][0]:
                        raise ValueError((name, tag, group))
                    for key in ["tp", "fp", "fn"]:
                        if sum(x[key] for x in rows) != total[key]:
                            raise ValueError((name, tag, group, key))
                a, b, c = total["tp"], total["fp"], total["fn"]
                for k, expected in [
                    ("precision", a / (a + b)),
                    ("recall", a / (a + c)),
                    ("f1", 2 * a / (2 * a + b + c)),
                ]:
                    if not isclose(total[k], expected, abs_tol=1e-10):
                        raise ValueError(k)
                fp = sum(
                    data["types"][k]["alerts"] for k in ("human_alone", "background")
                )
                if fp != b or a + c != 9645:
                    raise ValueError("class counts")
                count += 1
    print("V23 dog and fold totals OK", count)


if __name__ == "__main__":
    check()
