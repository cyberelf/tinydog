"""Only build additional supervision for the two training and two development partitions."""

import numpy as np
from pathlib import Path
from collections import defaultdict
from compare_labels import get
from prep import anno, rows

TYPES = {
    "Bark",
    "Bow-wow",
    "Dog",
    "Yip",
    "Howl",
    "Growling",
    "Whimper (dog)",
    "Pant (dog)",
}


def labels(part):
    if part not in ("cal", "room", "strong", "valid"):
        raise ValueError("evaluation recordings excluded from extra supervision")
    train = part in ("room", "strong")
    src = np.load(part + ("_yam.npz" if train else "_x.npz"))
    event = anno("train" if part == "strong" else part)
    n = src["paths"]
    ids = set(n)
    plus = defaultdict(list)
    if part in ("room", "cal"):
        assert ids == {r["path"] for r in rows("partitions.csv") if r["split"] == part}
        full = get(ids)
        assert set(full) == ids
        for path, items in full.items():
            plus[path] = [(s, e) for s, e, t in items if t in TYPES]
    j = np.arange(len(n))
    starts = (
        j - np.maximum.accumulate(np.where(np.r_[True, n[1:] != n[:-1]], j, 0))
    ) * 0.5

    def mark(events):
        return np.array(
            [
                any(b > t and a < t + 1 for a, b in events[Path(k).name])
                for k, t in zip(n, starts, strict=True)
            ]
        )

    y = mark(event)
    if not train:
        assert np.array_equal(y, np.load(part + "_dev.npz")["y"])
    broad = y | mark(plus)
    print(
        part,
        len(ids),
        len(y),
        int(y.sum()),
        int(broad.sum()),
        "added files",
        len(set(n[broad]) - set(n[y])),
    )
    np.savez(part + "_label8.npz", y=y, broad=broad, paths=n)


if __name__ == "__main__":
    for part in ("cal", "room", "strong", "valid"):
        labels(part)
