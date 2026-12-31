"""Paired cluster bootstrap, comparing the frozen operating points on the same recordings."""

import json

import numpy as np
from replay import ROOT, read


def interval(data, control, seed=101, trials=4000):
    ids, ix = np.unique([r["source"] for r in data["confirmed"]], return_inverse=True)
    result = dict(groups=len(ids), trials=trials, versus=control)
    weights = (
        np.random.default_rng(seed)
        .multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=trials)
        .astype(float)
    )
    for key, fields in [
        ("windows", ["tp", "found", "positive"]),
        ("events30", ["match30", "events", "references"]),
        ("events50", ["match50", "events", "references"]),
    ]:

        def scores(name):
            m = np.zeros((len(ids), 3))
            np.add.at(m, ix, [[r[f] for f in fields] for r in data[name]])
            tp, det, pos = (weights @ m).T
            return np.stack(
                [
                    tp / np.maximum(det, 1),
                    tp / np.maximum(pos, 1),
                    2 * tp / np.maximum(det + pos, 1),
                ],
                1,
            )

        a = scores("confirmed")
        delta = a - scores(control)
        result[key] = {
            label: {
                metric: np.quantile(v[:, j], [0.025, 0.975]).tolist()
                for j, metric in enumerate(("precision", "recall", "f1"))
            }
            for label, v in [("estimate", a), ("difference", delta)]
        }
    return result


if __name__ == "__main__":
    report = {}
    for p in ("fresh", "no_known_overlap", "test"):
        fresh = p != "test"
        data = read("fresh" if fresh else "test")
        if p == "no_known_overlap":
            data = {k: [r for r in d if not r["excluded"]] for k, d in data.items()}
        result = report[p] = {
            k: interval(data, k)
            for k in (["joint9", "grouped_peaks"] if fresh else ["vocal8"])
        }
        for name, a in result.items():
            print(
                p,
                name,
                [
                    (k, np.round(np.array(a[k]["difference"]["f1"]) * 100, 2).tolist())
                    for k in ["windows", "events30", "events50"]
                ],
            )
    (ROOT / "results" / "intervals.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
