"""Training-only ablation for confusable household noises and short overlaps."""

import json

import numpy as np
from prepare import CACHE


def weights(split, labels, ids):
    base = split.removesuffix("4000")
    assert base in ("room", "strong", "weak")
    w = np.ones(len(ids), "f")
    if base == "weak":
        meta = json.loads((CACHE / base / "supervision.json").read_text())
        for i, row in enumerate(meta):
            tag = set(row["weak"])
            if "Dog" not in tag and tag.intersection({"Cat", "Speech"}):
                w[ids == i] = 1.8 if "Cat" in tag else 1.25
        return w
    # Short overlap is intrinsically difficult when only past audio is available.
    w[(labels[:, 0] > 0) & (labels[:, 1:].sum(1) <= 2)] = 1.5
    if base == "strong":
        return w
    meta = json.loads((CACHE / base / "supervision.json").read_text())
    start = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    for a, b in zip(start, np.r_[start[1:], len(ids)], strict=True):
        record = meta[ids[a]]
        t = np.arange(b - a) * 0.5 + (0.25 if split.endswith("4000") else 0)
        for label, value in [("speech", 1.35), ("cat", 2.5)]:
            for lo, hi in record[label]:
                ix = a + np.flatnonzero((t < hi) & (t + 1 > lo) & (labels[a:b, 0] == 0))
                w[ix] = value
    return w


if __name__ == "__main__":
    from context import train

    for tap, past, expert, shift in [
        (10, 10, "home", False),
        (7, 8, "joint", True),
        (10, 10, "joint", True),
    ]:
        train(
            tap,
            past=past,
            weak=True,
            expert=expert,
            shift=shift,
            suffix="hard",
            n_epoch=12,
            hard=True,
        )
