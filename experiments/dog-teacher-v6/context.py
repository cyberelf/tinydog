"""Post-V6 experiment. Fit on the two development partitions only.

No gradients or parameter updates on any evaluation recording. Keep all windows, even at file boundaries.
"""

import itertools
from datetime import UTC, datetime

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from decision import data, proposals
from metrics import report
from scipy.special import expit


def base(a):
    return proposals("expanded", a, 0.0, 0.0)["mixed"]


def surroundings(q, names):
    # Neighbours across chunk boundaries are allowed only inside the same recording.
    n = len(q)

    def move(step):
        i = np.arange(n) + step
        j = i.clip(0, n - 1)
        return np.where((i == j) & (names[j] == names), q[j], -5.0)

    before, after = move(-1), move(1)
    bridge = expit(3.8 * (np.minimum(before, after) + 0.16))
    adjacent = expit(4 * (np.maximum(before, after) - 0.08))
    cluster = np.stack([move(i) for i in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)])
    series = expit(3 * (np.sort(cluster, axis=0)[-3] - 0.05))
    return bridge, adjacent, series


def cues(a, names):
    q = base(a)
    b, c, d = surroundings(q, names)
    # Low dog evidence next to isolated cat calls must not fill an arbitrarily long gap.
    cat = np.mean(
        [a["spec_" + k + "catPeak"] for k in ("atst", "passt", "beats")], axis=0
    )
    corroboration = expit(2.4 * (a["spec_avg"] + 0.85)) * expit(
        1.6 * (a["spec_avg"] - cat + 0.65)
    )
    return q, np.stack([b, c, d, corroboration])


def apply(x, w):
    return x[0] + np.einsum("i,ij->j", w, x[1])


def fit():
    a, y, h, _fold, names = data()
    x = cues(a, names)
    original = loadjson(ROOT / "selection.json")
    assert original["expanded"]["name"] == "mixed"
    # ±0.02 smoothing around the cut mitigates accidental ties.
    thresholds = np.arange(-55, 6, dtype="f8") / 100

    def rate(z, p):
        pos = np.sort(z[p & y])
        neg = np.sort(z[p & ~y])
        tp = len(pos) - np.searchsorted(pos, thresholds)
        fp = len(neg) - np.searchsorted(neg, thresholds)
        precision = tp / (tp + fp).clip(1)
        recall = tp / len(pos)
        return (
            precision,
            recall,
            2 * tp / (tp + fp + len(pos)),
            3.25 * tp / (tp + fp + 2.25 * len(pos)),
        )

    def ranked(w):
        q = apply(x, w)
        p, r, f, g = rate(q, ~h)
        _u, _v, s, t = rate(q, h)
        # Preserve the Barkopedia operating range. Increase the importance of
        # recall over the first experiment while penalizing false alarms.
        score = 0.46 * (0.7 * f + 0.3 * g) + 0.54 * (0.7 * s + 0.3 * t)
        score = np.convolve(score, np.ones(5) / 5, mode="same")
        score[(p < 0.90) | (r < 0.92)] = -1
        i = score.argmax()
        if score[i] < 0:
            return None
        cut = thresholds[i]
        return {
            "score": float(score[i]),
            "cut": float(cut),
            "weights": list(w),
            "valid": report(q[~h], y[~h], cut),
            "cal": report(q[h], y[h], cut),
        }

    ranks = []
    for w in itertools.product(
        [0, 0.10, 0.22, 0.36],
        [0, 0.08, 0.16],
        [0, 0.08, 0.20, 0.32],
        [0, 0.12, 0.25, 0.4],
    ):
        entry = ranked(w)
        if entry:
            ranks.append(entry)
    # A threshold-only control, and one model with at least one temporal coefficient.
    tuned = ranks[0]
    assert not any(tuned["weights"])
    temporal = max(
        [r for r in ranks if any(r["weights"][:3])], key=lambda z: z["score"]
    )
    cfg = {
        "tuned": tuned,
        "temporal": temporal,
        "same_cut": {"cut": temporal["cut"], "weights": [0] * 4},
        "original": {"cut": original["expanded"]["threshold"], "weights": [0] * 4},
    }
    dump(R / "second_search.json", ranks)
    for key in ("tuned", "temporal"):
        print(key, cfg[key], flush=True)
    dump(
        ROOT / "context.json",
        {
            "frozen": datetime.now(UTC).isoformat(),
            "candidates": 192,
            "qualified": len(ranks),
            "settings": cfg,
            "source": digest(ROOT / "context.py"),
            "base": digest(ROOT / "selection.json"),
        },
        exclusive=True,
    )


def settings():
    cfg = loadjson(ROOT / "context.json")
    assert (
        digest(ROOT / "context.py") == cfg["source"]
        and digest(ROOT / "selection.json") == cfg["base"]
    )
    return cfg["settings"]


if __name__ == "__main__":
    fit()
