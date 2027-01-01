"""Build private, anonymous log-mel arrays using the device frontend."""

import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

CACHE = Path(os.environ["C"])
EXP = Path(os.environ["E"])
WORK = Path(os.environ["T"])
TRAIN = ("strong", "room")
DEV = ("valid", "cal")


def load(path):
    return json.loads(path.read_text())


def clips(p):
    m = load(CACHE / p / "manifest.json")
    pcm = np.memmap(CACHE / p / "pcm.bin", dtype="<f4", mode="r").reshape(-1, 160000)
    pos = 0
    for _, n, _, end in m["files"]:
        pieces = []
        while pos < len(pcm) and m["chunks"][pos][0] < end:
            _, _, left, right = m["chunks"][pos]
            pieces.append(pcm[pos, left * 640 : right * 640])
            pos += 1
        raw = np.concatenate(pieces)[:n]
        assert len(raw) == n and n >= 16000
        yield np.clip(np.rint(raw * 32768), -32768, 32767).astype("<i2")
    assert pos == len(pcm)


def prepare(p):
    lib = ctypes.CDLL(str(WORK / "mel.so"))
    lib.extract.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    manifest = load(CACHE / p / "manifest.json")
    lens = np.array([r[1] for r in manifest["files"]])
    counts = lens // 8000 - 1
    if p == "anonymous72":
        kept = load(EXP / "dog-teacher-v72/results/anonymous72.json")
        exclude = {i for i, row in enumerate(kept) if not row["keep"]}
        ref = load(CACHE.parent / "local72/events.json")
        sources = [r["group"] for r in kept]
    else:
        sup = load(CACHE / p / "supervision.json")
        clean = load(EXP / "dog-teacher-v14/results/clean14.json")
        exclude = set(clean["strict" if p in TRAIN + ("weak",) else "exclude"][p])
        ref = [r["broad"] for r in sup]
        sources = [r["source"] for r in sup]
        if p == "cal":
            for (a, i), (b, j) in load(
                EXP / "dog-teacher-v14/results/fold_groups14.json"
            )["pairs"]:
                if a == b == p:
                    sources[j] = sources[i]
    assert len(lens) == len(ref) == len(sources)
    _, group_id = np.unique(sources, return_inverse=True)
    keep = np.isin(np.arange(len(lens)), list(exclude), invert=True)
    total = counts[keep].sum()
    x = np.lib.format.open_memmap(
        WORK / f"{p}.npy", mode="w+", dtype="i1", shape=(total, 96, 64)
    )
    # The window target is the original one-second annotation. Auxiliary
    # targets supervise six shorter regions as well as entire recordings.
    arrays = []
    pos = 0
    for i, raw in enumerate(clips(p)):
        if not keep[i]:
            continue
        length = counts[i]
        assert lib.extract(raw.ctypes.data, len(raw), x[pos].ctypes.data) == length
        t = np.arange(length, dtype=float) * 0.5
        hit = np.zeros((length, 6), dtype=bool)
        for a, b in ref[i]:
            left = t[:, None] + np.arange(6) / 6
            hit |= (a < left + 1 / 6) & (b > left)
        y = np.array([any(a < s + 1 and b > s for a, b in ref[i]) for s in t])
        assert np.array_equal(hit.any(axis=1), y)
        arrays.append(
            np.column_stack(
                [y, hit, np.full(len(t), i), np.full(len(t), group_id[i]), t]
            )
        )
        pos += length
    assert pos == total
    data = np.vstack(arrays)
    if p in DEV:
        import csv

        with (EXP / f"dog-teacher-v14/results/{p}_fold14.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert np.array_equal([int(a["actual"]) for a in rows], data[:, 0])
        assert np.array_equal([int(a["step"]) for a in rows], data[:, 9] * 2)
    if p == "anonymous72":
        assert np.array_equal(
            data[:, 0], [int(v) for row in kept if row["keep"] for v in row["truth"]]
        )
    np.savez(
        WORK / f"{p}_labels.npz",
        y=data[:, :7].astype("f"),
        ids=data[:, 7].astype("i"),
        groups=data[:, 8].astype("i"),
        offset=data[:, 9].astype("f"),
        lens=lens[keep],
    )
    x.flush()
    print(
        p,
        len(lens[keep]),
        len(x),
        int(data[:, 0].sum()),
        len(np.unique(data[:, 8])),
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or TRAIN + ("weak",) + DEV:
        prepare(name)
