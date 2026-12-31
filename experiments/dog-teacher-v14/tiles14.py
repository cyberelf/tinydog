"""Exact interval supervision at both offsets of the 40 ms encoder grid.
Consecutive evaluation windows start 25 ticks apart, including odd grid offsets.
"""

import numpy as np
from cache11 import CACHE, index
from learn13 import TRAIN, refs
from targets import wins
from tempo12 import inputs

SPANS = (1, 5, 25, 50)
HZ = 50


def count(n):
    return max(1, n // 8000 - 1)


def reference(rec, n, frames):
    # Each row represents the left endpoint of an interval, in units of 20 ms.
    tick = np.arange(2 * frames)
    start = tick / HZ
    end = (tick[:, None] + np.asarray(SPANS)[None, :]) / HZ
    valid = (tick[:, None] + np.asarray(SPANS)[None, :]) * 320 <= n
    valid[0, :] = True
    label = np.zeros_like(valid)
    for a, b in rec["broad"]:
        label |= (b > start[:, None]) & (a < end)
    uid = np.arange(count(n)) * 25
    assert valid[uid, -1].all() and np.array_equal(
        label[uid, -1], wins(rec["broad"], n)
    )
    for j, (s, t) in enumerate(zip(SPANS, SPANS[1:])):
        if len(label) < t:
            continue
        # Composition must have the same semantics as the unmodified benchmark.
        rows = np.arange(len(label) - t + 1)[:, None] + np.arange(0, t, s)
        if not np.array_equal(label[: len(rows), j + 1], label[rows, j].any(axis=1)):
            raise ValueError("disagreement between direct and assembled labels")
    return np.stack([label, valid], axis=2).reshape(frames, 2, 4, 2).astype("f")


def labels(part):
    if part not in TRAIN:
        raise ValueError("training split only")
    files = index(part)["files"]
    return np.concatenate(
        [
            reference(y, n, b - a)
            for y, (_, n, a, b) in zip(refs(part), files, strict=True)
        ]
    )


def data(part, keys):
    files = index(part)["files"]
    arr = []
    for k in keys:
        if k in ("wavlm", "phones", "acoustic"):
            from speech14 import tracks

            y = tracks(part)
            if k == "acoustic":
                y = y[:, :768]
            if k == "phones":
                y = y[:, 768:]
        elif k == "aves" or k == "species":
            from animal13 import frames

            y = frames(part, k == "aves").astype("f2")
        elif k == "eat":
            from eat13 import COLUMNS

            y = np.memmap(
                CACHE / part / "eat13.bin",
                dtype="f2",
                mode="r",
                shape=(files[-1][3], len(COLUMNS)),
            )
        elif k == "cochlea":
            from cochlea14 import make

            y = make(part)
        else:
            y = inputs(part, [k])[0]
        arr.append(y)
    x = np.column_stack(arr)
    widths = [m.shape[1] for m in arr]
    return x, files, widths


def verify():
    for n in [1, 377, 731, 15999, 16000, 16001, 23999, 24000, 32000, 160000]:
        for ev in [
            [],
            [(0, 0.001)],
            [(1, 1.02)],
            [(0.49, 0.5)],
            [(1.499999, 1.51)],
            [(0.00001, 0.1), (0.8, 0.999), (1.3, 1.5)],
        ]:
            reference({"broad": ev}, n, (n + 639) // 640)
    for p in ("strong", "room", "valid", "cal", "animal"):
        q = [
            reference(r, n, b - a)
            for r, (_, n, a, b) in zip(refs(p), index(p)["files"], strict=True)
        ]
        print(p, len(q), sum(len(x) for x in q), flush=True)


if __name__ == "__main__":
    verify()
