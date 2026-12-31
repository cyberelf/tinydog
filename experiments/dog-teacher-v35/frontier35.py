"""Optimistic limit of recording-specific thresholds. Never deploy these labels.
The replay needs only counts, with neither order of recordings nor time positions.
"""

import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
INF = 10**7


def merge(profiles):
    costs = [0]
    for row in profiles:
        n = max(t for t, _ in row)
        step = [INF] * (len(costs) + n)
        for t, f in row:
            for u, c in enumerate(costs):
                step[t + u] = min(step[t + u], c + f)
        costs = step
    return costs


def limit(profiles):
    fp = merge(profiles)
    n = len(fp) - 1
    minimum = (19 * n + 19) // 20

    def row(k):
        t = fp[k]
        return {
            "tp": k,
            "fp": t,
            "fn": n - k,
            "precision": k / max(1, k + t),
            "recall": k / n,
            "f1": 2 * k / (n + k + t),
        }

    ids = [i for i, c in enumerate(fp) if c < INF]
    enough = [i for i in ids if i >= minimum]
    high = [i for i in ids if i and 19 * fp[i] <= i]
    joint = [i for i in enough if 19 * fp[i] <= i]
    best = max(ids, key=lambda k: min(k / max(1, k + fp[k]), k / n))
    return {
        "positive_files": len(profiles),
        "positive_windows": n,
        "required_tp": minimum,
        "minimum_fp_if_recall95": min(fp[i] for i in enough),
        "best_precision_at_recall95": row(max(enough, key=lambda i: i / (i + fp[i]))),
        "best_recall_at_precision95": row(max(high)) if high else None,
        "balanced": row(best),
        "can_reach": bool(joint),
    }


def verify():
    # Includes ties and a case where an additional false alarm is the only way
    # to collect several true positives together.
    profiles = [[[0, 0], [1, 1], [3, 1]], [[0, 0], [1, 0], [2, 1]], [[0, 0], [2, 2]]]
    a = merge(profiles)
    for k, c in enumerate(a):
        expected = min(
            (
                sum(f for _, f in s)
                for s in product(*profiles)
                if sum(t for t, _ in s) == k
            ),
            default=INF,
        )
        if c != expected:
            raise ValueError("frontier")
    for p, n in [("valid", 908), ("cal", 851)]:
        values = json.loads((RES / (p + "_profiles35.json")).read_text())
        ref = json.loads((RES / (p + "_bounds35.json")).read_text())
        if set(values) != set(ref):
            raise ValueError("missing case")
        for k, v in values.items():
            z = limit(v)
            if z != ref[k] or z["positive_windows"] != n:
                raise ValueError((p, k))
        print(p, len(values), "conditional threshold limits checked")


if __name__ == "__main__":
    verify()
