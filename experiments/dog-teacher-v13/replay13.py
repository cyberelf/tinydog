"""Standard-library replay of anonymized fold decisions. No audio or weights needed."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError("invalid record: " + name)


def table(name, expected_files, expected_steps):
    tp, fp, fn, extra = 0, 0, 0, 0
    previous = -1
    step = 0
    with (RES / (name + "_oof.csv")).open() as f:
        cells = csv.reader(f)
        require(
            next(cells)
            == ["recording", "step", "actual", "decision", "flagged_windows"],
            name,
        )
        total = 0
        for row in cells:
            k, i, y, p, n = map(int, row)
            require(y in (0, 1) and p in (0, 1) and int(n > 0) == p and n >= 0, name)
            if k != previous:
                require(k == previous + 1, name)
                step = 0
                previous = k
            require(i == step, name)
            if name == "weak":
                require(i == 0, name)
            else:
                require(n == p, name)
            tp += y * p
            fp += (1 - y) * p
            fn += y * (1 - p)
            extra += (1 - y) * n
            total += 1
            step += 1
    require(previous + 1 == expected_files and total == expected_steps, name)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        achieved=min(precision, recall) >= 0.95,
    ), extra


def check():
    record = json.loads((ROOT / "frozen.json").read_text())
    require(record["scope"] == "development_only", "scope")
    for name, h in record["hashes"].items():
        v, k = name.split("/", 1)
        folder = ROOT if v == "v13" else ROOT.parent / ("dog-teacher-" + v)
        path = folder / k
        if k.endswith(".py") or k.startswith("results/") or path.exists():
            require(path.is_file() and sha(path) == h, name)
    for name, h in record["decisions"].items():
        require(sha(RES / name) == h, name)
    for name, h in record["assets"].items():
        f = ROOT / "assets" / name
        if f.exists():
            require(sha(f) == h, name)
    cal = table("cal", 591, 11168)[0]
    valid = table("valid", 200, 1903)[0]
    weak, false_windows = table("weak", 1213, 1213)
    h = json.loads((RES / (record["source"]["room13"] + ".json")).read_text())
    b = json.loads((RES / (record["source"]["vocal13"] + ".json")).read_text())
    q = h["rules"][h["primary"]]
    r = b["options"][b["primary"]]
    require(
        record["rules"]["room13"] == q["rule"]
        and record["rules"]["vocal13"] == r["rule"],
        "operating rules",
    )
    require(
        cal == q["cal"]
        and weak == q["weak"]
        and q["negative_windows"] == false_windows,
        "household development",
    )
    require(valid == r["estimate"]["oof"], "vocal development")
    return dict(cal=cal, valid=valid, weak=weak)


if __name__ == "__main__":
    for key, r in check().items():
        print(
            "V13 development",
            key,
            "P %.2f%% R %.2f%% F1 %.2f%%"
            % tuple(100 * r[k] for k in ["precision", "recall", "f1"]),
        )
