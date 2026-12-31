"""Distribution-specific annotation joins kept separate from inference."""

import json
from pathlib import Path

import numpy as np
from compare_labels import get
from frames import CACHE, ROOT, SR
from prep import anno, rows
from resources import FILES, verify
from truth8 import TYPES

DEV = ("room", "cal", "strong", "valid")


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a < out[-1][1] - 1e-9:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def wins(events, samples):
    starts = 0.5 * np.arange(max(1, 1 + (samples - SR) // 8000))
    pos = np.zeros(len(starts), bool)
    for a, b in events:
        pos |= (b > starts) & (a < starts + 1.0)
    return pos


def prepare(part):
    if part not in DEV:
        raise ValueError("test partitions forbidden")
    z = CACHE / part
    items = json.loads((z / "manifest.json").read_text())["files"]
    labels = anno("train" if part == "strong" else part)
    add = {}
    if part in ("room", "cal"):
        ids = {p for p, _, _, _ in items}
        assert ids == {r["path"] for r in rows("partitions.csv") if r["split"] == part}
        for k in FILES:
            if k.endswith(".tsv"):
                verify(Path(k), FILES[k][1])
        add = get(ids)
        assert set(add) == ids
    targets = []
    nraw = 0
    missing = 0
    original = 0
    for path, n, a, b in items:
        length = n / SR
        orig = labels[Path(path).name]
        extra = [(s, e) for s, e, t in add.get(path, []) if t in TYPES]
        raw = orig + extra
        original += len(orig)
        nraw += len(raw)
        clean = union([(max(0.0, s), min(length, e)) for s, e in raw])
        assert np.array_equal(wins(clean, n), wins(raw, n)) or length < 1
        missing += int(not clean)
        targets.append(clean)
    stats = dict(
        files=len(items),
        empty=missing,
        original_annotations=original,
        before_dedup=nraw,
        segments=sum(map(len, targets)),
        seconds=round(sum(b - a for ev in targets for a, b in ev), 3),
        positive_windows=int(
            sum(
                wins(e, n).sum() for (_, n, _, _), e in zip(items, targets, strict=True)
            )
        ),
    )
    print(part, stats, flush=True)
    (z / "targets.json").write_text(json.dumps(targets))
    return stats


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:] or DEV:
        stats = prepare(part)
        (ROOT / "results" / ("data_" + part + ".json")).write_text(
            json.dumps(stats, indent=2) + "\n"
        )
