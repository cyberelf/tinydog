"""Benchmark a recording-independent threshold in the historical domain."""

import numpy as np
from boundary78 import RES
from folds78 import archive, fetch, group_ci, log, metric, write

SEEDS = tuple(range(7801, 7811))
PRIMARY = "mean_balance"


def mix(a, b):
    return dict(
        a=a,
        b=b,
        mean=(a + b) / 2,
        minimum=np.minimum(a, b),
        maximum=np.maximum(a, b),
        first=0.75 * a + 0.25 * b,
        last=0.25 * a + 0.75 * b,
    )


def cuts(y, z):
    if not (np.isfinite(z).all() and 0 < y.sum() < len(y)):
        raise ValueError("sample")
    order = np.argsort(-z)
    a = z[order]
    i = np.flatnonzero(np.r_[a[1:] != a[:-1], True])
    n = i + 1
    hit = y[order].cumsum()[i]
    p = hit / n
    r = hit / y.sum()
    f = 2 * hit / (n + y.sum())
    points = (a[i] + a[np.minimum(i + 1, len(a) - 1)]) * 0.5
    quality = np.minimum(p, r)
    # Give precedence to the worse of precision/recall. Resolve ties by F1, then distance to baseline.
    best = np.lexsort((-abs(points), f, quality))[-1]
    high = np.lexsort((-abs(points), quality, f))[-1]
    return dict(
        balance=float(points[best]),
        half=float(points[best] * 0.5),
        f1=float(points[high]),
    )


def cv(d, z):
    table = {
        k: np.full((len(SEEDS), len(z)), np.nan) for k in ["balance", "half", "f1"]
    }
    fitted = []
    for j, seed in enumerate(SEEDS):
        for tr, te in d.splits(seed):
            thresholds = cuts(d.y[tr], z[tr])
            for k, c in thresholds.items():
                table[k][j, te] = z[te] - c
            fitted.append(thresholds)
    return table, fitted


def run():
    d = fetch()
    allz = {}
    results = {}
    parameters = {}
    for name, z in mix(d.a, d.b).items():
        allz[name] = z
        m = metric(d.y, z)
        results[name] = {"metrics": m}
        log(name, m)
        table, r = cv(d, z)
        params = cuts(d.y, z)
        parameters[name] = dict(final=params, folds=r)
        for mode, values in table.items():
            key = name + "_" + mode
            allz[key] = np.median(values, axis=0)
            m = metric(d.y, allz[key])
            folds = [metric(d.y, v) for v in values]
            results[key] = dict(
                metrics=m, by_seed=folds, passing=sum(t["passed"] for t in folds)
            )
            log(key + " " + str(results[key]["passing"]) + "/10", m)
    archive(d, allz, 78)
    write(RES / "metrics78.json", dict(primary=PRIMARY, seeds=SEEDS, models=results))
    write(RES / "cuts78.json", parameters)
    intervals = {
        k: group_ci(d, d.b, allz[k]) for k in [PRIMARY, "a_balance", "b_balance"]
    }
    write(RES / "paired78.json", intervals)


if __name__ == "__main__":
    run()
