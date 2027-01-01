"""Contrast exact annotations with independent detector support, without changing evaluation labels."""

import numpy as np
from archive71 import RES, STORE
from cache11 import index
from domestic70 import features
from fit24 import apply
from learning import save
from pool71 import DOG, labels, selected
from screen71 import PART
from targets import wins


def observations():
    with np.load(STORE / "targets71.npz") as src:
        d = {k: src[k] for k in src.files}
    files = index(PART)["files"]
    p, _ = labels()
    keys = selected()
    intervals = [
        [(a, min(b, n / 16000)) for c, a, b in p[k] if c == DOG and a < n / 16000]
        for k, (_, n, *_) in zip(keys, files, strict=True)
    ]

    def mask(m):
        return np.concatenate(
            [
                wins([(a, b) for a, b in ev if b - a <= m], n)
                for ev, (_, n, *_) in zip(intervals, files, strict=True)
            ]
        )

    if not np.array_equal(mask(np.inf), d["poly"]):
        raise ValueError("time labels")
    d["short"] = mask(5.0)
    d["medium"] = mask(10.0)
    d["score"] = apply(PART, "w24_ref")
    d["peak"] = features(PART, "single")[:, 1]
    if any(v.shape != d["use"].shape or not np.isfinite(v).all() for v in d.values()):
        raise ValueError("evidence")
    return d, intervals


def review():
    d, intervals = observations()
    data = {}
    for name, w in {
        "poly_negative": ~d["poly"],
        "up_to_5": d["short"],
        "5_to_10": d["medium"] & ~d["short"],
        "over_10": d["poly"] & ~d["medium"],
        "poly_only": d["poly"] & ~d["mono"],
        "both": d["poly"] & d["mono"],
    }.items():
        m = d["use"] & w
        a, b = d["score"][m] >= 0, d["peak"][m] >= 0
        row = dict(
            count=int(m.sum()),
            tree=int(a.sum()),
            peak=int(b.sum()),
            either=int((a | b).sum()),
            both=int((a & b).sum()),
        )
        data[name] = row
        print(name, row, flush=True)
    if (
        sum(
            data[k]["count"] for k in ("poly_negative", "up_to_5", "5_to_10", "over_10")
        )
        != d["use"].sum()
    ):
        raise ValueError("partition")
    durations = np.array([b - a for ev in intervals for a, b in ev])
    print(len(durations), np.quantile(durations, [0.5, 0.9, 0.95, 1]))
    save(
        dict(
            windows=data,
            all_intervals=dict(
                total=len(durations),
                over_10=int((durations > 10).sum()),
                maximum=float(durations.max()),
                median=float(np.median(durations)),
            ),
        ),
        RES / "review71.json",
    )
    np.savez(STORE / "evidence71.npz", **d)


if __name__ == "__main__":
    review()
