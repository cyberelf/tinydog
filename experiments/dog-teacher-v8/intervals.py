"""Paired recording/channel bootstrap and retrospective threshold diagnostic."""

from pathlib import Path
import json
import numpy as np
from replay import read

ROOT = Path(__file__).parent


def band(val):
    return [float(x) for x in np.quantile(val, [0.025, 0.975])]


def resample(part, clean=False):
    rows, keys = read(part, clean)
    groups = np.unique([r["source"] for r in rows], return_inverse=True)[1]
    y = np.array([r["truth"] for r in rows], bool)
    counts = []
    for key in keys:
        z = np.array([r[key] for r in rows], bool)
        counts.extend([np.bincount(groups, weights=v) for v in (z & y, z & ~y, ~z & y)])
    size = int(max(groups)) + 1
    draws = np.random.default_rng(20261231).multinomial(
        size, np.full(size, 1.0 / size), 5000
    )
    a = (draws @ np.stack(counts, axis=1)).reshape(5000, len(keys), 3)
    tp, fp, fn = a.transpose(2, 0, 1)
    scores = {
        "f1": 2 * tp / (2 * tp + fp + fn),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
    }
    metrics = {
        k: {m: band(s[:, i]) for m, s in scores.items()} for i, k in enumerate(keys)
    }
    pairs = [
        ("joint9", "wide8"),
        ("wide8", "same_rules8"),
        ("wide8", "base8"),
        ("wide8", "v6"),
        ("joint9", "v6"),
        ("vocal8", "v6"),
        ("home", "v6"),
    ]
    return {
        "groups": size,
        "resamples": len(a),
        "model_intervals": metrics,
        "paired_delta_f1": {
            k + "-" + v: band(
                scores["f1"][:, keys.index(k)] - scores["f1"][:, keys.index(v)]
            )
            for k, v in pairs
        },
    }


if __name__ == "__main__":
    d = {
        "fresh": resample("fresh"),
        "test": resample("test"),
        "no_known_train": resample("fresh", "strong"),
    }
    (ROOT / "results" / "intervals.json").write_text(json.dumps(d, indent=2) + "\n")
    for k in ("fresh", "test"):
        print(
            k,
            {
                t: np.round(np.array(a) * 100, 2).tolist()
                for t, a in d[k]["paired_delta_f1"].items()
            },
        )
