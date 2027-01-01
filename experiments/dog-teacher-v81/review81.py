"""Stratify held-out V76 errors by distance and generate a shuffled listening queue."""

from collections import Counter
from pathlib import Path

import numpy as np
from blend76 import STORE
from cache11 import CACHE, index
from clean14 import usable
from fit12 import boundaries
from folds78 import write
from learn13 import refs, truth

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOCAL = Path("local81")
PART = "valid"


def split(k):
    g, st = boundaries(PART)
    y = truth(PART)
    z = np.load(STORE / (PART + ".npz"))[k]
    if not usable(PART).all() or not np.isfinite(z).all():
        raise ValueError("coverage")
    a = refs(PART)
    files = index(PART)["files"]
    yam, at, pa = [
        np.load(CACHE / PART / (name + ".npy")) for name in ["yam", "atst", "passt"]
    ]
    risk = (
        (yam[:, 132:277].max(1) > 0.012)
        | (yam[:, 24:35].max(1) > 0.04)
        | (np.maximum(at[:, 18], pa[:, 18]) > -4.5)
    )
    assert len(risk) == len(g) == len(z)
    totals = {"fp": Counter(), "fn": Counter()}
    whole = Counter()
    queue = []
    for i, (r, (_, n, *_)) in enumerate(zip(a, files, strict=True)):
        ids = np.flatnonzero(g == i)
        t = z[ids] >= 0
        u = y[ids]
        if not np.any(t != u):
            continue
        target = None
        if not t.any() or not u.any():
            target = "missed" if not t.any() else "spurious"
            whole[target] += 1
            if not risk[ids].any():
                queue.append(
                    dict(
                        part=PART,
                        i=i,
                        duration=n / 16000,
                        reason=target,
                        events=r["broad"],
                        pred=(np.flatnonzero(t) / 2).tolist(),
                        wrong=int((t != u).sum()),
                    )
                )
        for j in np.flatnonzero(t != u):
            e = max(
                (min(b, j * 0.5 + 1) - max(a, j * 0.5) for a, b in r["broad"]),
                default=-99.0,
            )
            if (e > 0) != u[j]:
                raise ValueError("grid")
            bucket = target or (
                "within_100ms"
                if abs(e) <= 0.1 + 1e-9
                else "100_to_250ms"
                if abs(e) <= 0.25 + 1e-9
                else "over_250ms"
            )
            totals["fp" if t[j] else "fn"][bucket] += 1
    np.random.default_rng(8101).shuffle(queue)
    return dict(windows=totals, whole=whole, screened=len(queue)), queue


if __name__ == "__main__":
    report = {}
    LOCAL.mkdir(exist_ok=True)
    for k in ["anchor", "either"]:
        report[k], queue = split(k)
        print(k, report[k], flush=True)
    write(RES / "whole81.json", report)
    write(LOCAL / "key.json", queue)
    print([round(r["duration"], 2) for r in queue])
