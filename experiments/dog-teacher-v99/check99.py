"""Check independently scored folds, confusion counts and ranking ranges offline."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(ROOT.parent / ("v91" if (ROOT.parent / "v91").exists() else "dog-teacher-v91")),
)
from verify91 import rows, load


def check():
    stats = load(ROOT / "results" / "metrics99.json")
    ap = load(ROOT / "results" / "ap99.json")
    if set(stats) != set(ap) or set(ap) != {"cal", "weak", "history"}:
        raise ValueError("partition")
    total = 0
    for k, r in stats.items():
        if len(r) != 1 + 9 * 4 * 11 or len(ap[k]) != 9:
            raise ValueError("bank")
        for v in ap[k].values():
            if len(v) != (1 if k == "weak" else 9) or not all(
                0 <= x <= 1 for x in v.values()
            ):
                raise ValueError("scores")
        total += rows("anonymous72" if k == "history" else k, r)
    for a, p, b in [
        ("cal", "history_0p025_sequence_conditional", [717, 101, 134]),
        ("history", "history_0p025_sequence_conditional", [1036, 38, 33]),
        ("weak", "cal_0p3_near_conditional", [191, 2, 0]),
    ]:
        v = stats[a][p]["files" if a == "weak" else "windows"]
        if [v["tp"], v["fp"], v["fn"]] != b:
            raise ValueError("example")
    print("V99 verified", total, "rows")


if __name__ == "__main__":
    check()
