"""Listen-only provisional timing labels, restricted to whole-file agreement."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from learning import save
from partial26 import WEAK, data, outputs
from select56 import RES, ROOT, queue

KEYS = {
    "rows": "f35f0e917610765211c72aaa6f3c49946af55d9179b1b369f46af27693da39d1",
    "notes": "24d74a669055ba5e4ec792622cf74b7430983cdf82cff0e4488dc8716d38e432",
}


def table():
    mapping = json.loads(Path("private56.json").read_text())
    path = ROOT / "audit56.csv"
    if (
        hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
        != KEYS["rows"]
        or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != KEYS["notes"]
    ):
        raise ValueError("listening order or notes changed")
    with path.open() as f:
        notes = list(csv.DictReader(f))
    if [int(k["order"]) for k in notes] != list(range(119)) or len(mapping) != 119:
        raise ValueError("missing decision")
    return list(zip(mapping, notes, strict=True))


def select(extended=False):
    g, st, ok, dog = data()
    y = np.zeros(len(g), bool)
    weight = np.zeros(len(g), "f")
    records = Counter()
    files = Counter()
    clipped = 0
    for item, line in table():
        i = item["i"]
        assert item["part"] == WEAK and ok[i]
        flag = line["confidence"]
        intervals = line["intervals"]
        ref = bool(dog[i])
        records[(flag, "tag" if ref else "unmarked")] += 1
        if (
            flag == "unsure"
            or ((flag == "absent") == ref)
            or (flag == "maybe" and not extended)
        ):
            continue
        idx = np.flatnonzero(g == i)
        files[flag] += 1
        if flag == "absent":
            assert not intervals
            weight[idx] = 1.0
            continue
        # Robust positives overlap the estimated event after translating it
        # either way by 120 ms. Leave the 280 ms negative collar unlabelled.
        starts = 0.5 * (idx - st[i])
        margin = np.full(len(idx), -np.inf)
        for pair in intervals.split(","):
            a, b = map(float, pair.split("-"))
            r = min(item["duration"], b)
            clipped += int(b > r)
            if a >= r:
                continue
            assert 0 <= a < r
            margin = np.maximum(margin, np.minimum(starts + 1 - a, r - starts))
        y[idx] = margin > 0.12
        weight[idx] = np.where(margin > 0.12, 1.0, np.where(margin < -0.28, 0.36, 0.0))
        if flag == "maybe":
            weight[idx] *= 0.35
    keep = weight > 0
    # Matched control: same indices, same confidence weights, independent times.
    z = outputs().mean(1)
    pseudo = (z >= 0) & dog[g]
    if not np.all(ok[g[keep]]) or sum(files.values()) != (57 if extended else 34):
        raise ValueError("selection")
    stats = {
        "seen": {k + "_" + s: v for (k, s), v in records.items()},
        "included": dict(files),
        "windows": int(keep.sum()),
        "heard_positive": int((keep & y).sum()),
        "teacher_positive": int((keep & pseudo).sum()),
        "weight": float(weight.sum()),
        "add": int((keep & y & ~pseudo).sum()),
        "remove": int((keep & ~y & pseudo).sum()),
        "clipped_ends": clipped,
    }
    return keep, y, pseudo, weight, stats


if __name__ == "__main__":
    assert queue() == [r for r, _ in table()]
    result = {k: select(k == "extended")[-1] for k in ("clear", "extended")}
    print(result)
    save(result, RES / "selection56.json")
