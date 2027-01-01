"""Predict two 20 ms subframes per 40 ms encoder step. No split half-second shifts."""

from pathlib import Path

import numpy as np
from cache11 import index
from clean14 import usable
from fit12 import boundaries
from learn13 import refs, truth
from learning import save
from targets import wins

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
TMP = Path("local97")
TRAIN = ("strong", "room", "animal", "extra")
DEV = ("valid", "cal", "anonymous72", "weak")
STEP = 320
FREQ = 50


def subframes(ns, events):
    # Output length is rounded up to a multiple of two, matching the acoustic grid.
    frames = (ns + 639) // 640
    ticks = np.arange(2 * frames + 1, dtype="d") / FREQ
    target = np.zeros(2 * frames, bool)
    for a, b in events:
        if not (np.isfinite([a, b]).all() and b > a):
            raise ValueError("invalid annotation")
        target |= (ticks[:-1] < b) & (ticks[1:] > a)
    return target


def windows(frame, ns, width=50, stride=25):
    if len(frame) != 2 * ((ns + 639) // 640):
        raise ValueError("grid")
    if ns < width * STEP:
        return np.asarray([np.max(frame)])
    n = 1 + (ns - width * STEP) // (stride * STEP)
    blocks = np.lib.stride_tricks.sliding_window_view(frame, width)[::stride]
    return blocks[:n].max(1)


def check():
    rng = np.random.default_rng(9703)
    for n in (
        1,
        319,
        640,
        9900,
        15999,
        16000,
        16001,
        23999,
        24000,
        32001,
        59999,
        160000,
        191293,
    ):
        duration = n / 16000
        for _ in range(16):
            a = rng.uniform(0, duration)
            b = rng.uniform(a, duration)
            events = [[a, b]]
            if duration > 1.5:
                events += [[0.5, 1.0], [1.5, min(1.500001, duration)]]
            y = subframes(n, events)
            if not np.array_equal(windows(y, n), wins(events, n)):
                raise ValueError("synthetic alignment")
    result = {}
    for p in TRAIN:
        meta = index(p)["files"]
        use = usable(p)
        mask = use[boundaries(p)[0]]
        files = 0
        seq = []
        ticks = events = clipped = 0
        for enabled, row, (_, ns, _, _) in zip(use, refs(p), meta, strict=True):
            if not enabled:
                continue
            files += 1
            y = subframes(ns, row["broad"])
            seq.append(windows(y, ns))
            events += len(row["broad"])
            clipped += sum(b > ns / 16000 or a < 0 for a, b in row["broad"])
            ticks += (ns + 319) // 320
        output = np.concatenate(seq)
        reference = truth(p)[mask]
        mismatches = int((output != reference).sum())
        result[p] = dict(
            files=files,
            events=events,
            exceeding=clipped,
            steps=ticks,
            windows=len(output),
            positive=int(output.sum()),
            errors=mismatches,
        )
        print(p, result[p], flush=True)
        if mismatches:
            raise ValueError("window equivalence")
    save(result, RES / "grid97.json")


if __name__ == "__main__":
    check()
