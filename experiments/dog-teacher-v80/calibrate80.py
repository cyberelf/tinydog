"""Group-held validation for two home thresholds with a prior on the scene veto."""

import numpy as np
from folds78 import archive, fetch, group_ci, log, metric, write
from gates80 import PRIVATE, RES, combinations, components, decision
from lock72 import TAG
from tune78 import SEEDS

PRIMARY = "a_local"


def best(y, a, x):
    # A cell contains all scores at least as high as each of the two candidate cutoffs.
    r = np.arange(-20, 21) / 10
    c = np.arange(-60, 101) / 40
    i = np.searchsorted(r, a, side="right") - 1
    j = np.searchsorted(c, x, side="right") - 1
    active = (i >= 0) & (j >= 0)

    def count(ok):
        u = active & ok
        v = np.bincount(i[u] * len(c) + j[u], minlength=len(r) * len(c)).reshape(
            len(r), len(c)
        )
        return np.cumsum(np.cumsum(v[::-1, ::-1], 0), 1)[::-1, ::-1]

    tp = count(y)
    alarms = count(np.ones(len(y), bool))
    num = y.sum()
    p = tp / np.maximum(1, alarms)
    recall = tp / num
    f = 2 * tp / (alarms + num)
    quality = 0.8 * np.minimum(p, recall) + 0.2 * f
    dc = r[:, None] ** 2
    dx = c[None, :] ** 2
    out = {}
    for mode, penalty in [
        ("local", 10 * dc),
        ("scene", 10 * dx),
        ("both", 0.00002 * dc),
        ("shrink", 0.002 * dc),
    ]:
        score = quality - penalty - 0.000001 * dx
        l, k = np.unravel_index(score.argmax(), score.shape)
        if mode == "local" and r[l] != 0 or mode == "scene" and c[k] != 0:
            raise ValueError("fixed dimension")
        pair = [float(r[l]), float(c[k])]
        out[mode] = pair
        m = metric(y, decision((a, x), pair))
        assert m["tp"] == tp[l, k] and m["fp"] + m["tp"] == alarms[l, k]
    return out


def run():
    d = fetch()
    allz = {}
    params = {}
    results = {}
    pairs = combinations(*(v[d.keep] for v in components(TAG)))
    for k, z in zip(["a", "b"], [d.a, d.b], strict=True):
        np.testing.assert_allclose(np.minimum(*pairs[k]), z, atol=1.0e-7, rtol=0)
    folds = [list(d.splits(seed)) for seed in SEEDS]
    for name, (a, x) in pairs.items():
        fitted = best(d.y, a, x)
        pred = {k: np.full((len(SEEDS), len(d.y)), np.nan) for k in fitted}
        table = {k: [] for k in fitted}
        for j, splits in enumerate(folds):
            for tr, te in splits:
                cuts = best(d.y[tr], a[tr], x[tr])
                for k, t in cuts.items():
                    table[k].append(t)
                    pred[k][j, te] = decision((a[te], x[te]), t)
        for k, v in pred.items():
            key = name + "_" + k
            params[key] = dict(final=fitted[k], folds=table[k])
            allz[key] = np.median(v, 0)
            metrics = metric(d.y, allz[key])
            values = [metric(d.y, z) for z in v]
            passing = sum(j["passed"] for j in values)
            results[key] = dict(metrics=metrics, by_seed=values, passing=passing)
            log(f"{key} {passing}/10", metrics)
    archive(d, allz, 80, RES, PRIVATE)
    write(RES / "metrics80.json", dict(primary=PRIMARY, models=results, seeds=SEEDS))
    write(RES / "cuts80.json", params)
    write(
        RES / "paired80.json",
        {k: group_ci(d, d.b, allz[k]) for k in [PRIMARY, "a_shrink", "average_shrink"]},
    )


if __name__ == "__main__":
    run()
