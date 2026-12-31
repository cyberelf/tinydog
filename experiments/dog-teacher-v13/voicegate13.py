"""Check a file-level vocal gate with channel-grouped held-out calibration.
The gate, conditional expert, regularization, and threshold are refitted for every fold.
"""

import argparse

import numpy as np
from combine11 import groups, primary
from factor12 import fit, scores
from fit12 import boundaries
from learn13 import RES, truth
from learning import report, save, threshold
from select12 import LEAN, rate
from sklearn.model_selection import StratifiedGroupKFold

COMPACT = ["tag_strong", "dense_strong_embed", "enhanced_strong", "t12_de", "a13_atst"]
DETAIL = ["b13_detail", "b13_pos", "b13_sparse"]
SCENE = ["v13_voice", "v13_bio", "v13_dur"]


def matrix(p, keys):
    g, st = boundaries(p)
    cols = []
    for k in keys:
        if k.startswith("max/"):
            z = np.maximum.reduceat(primary(p, k[4:]), st)
        else:
            z = primary(p, k)
        cols.append(z)
    x = np.column_stack(cols).astype("d").clip(-7.0, 7.0)
    assert np.isfinite(x).all()
    return x


def combine(v, a, method):
    if method == "direct":
        return v
    if method == "floor":
        return np.minimum(v, a * 1.5 + 0.6)
    if method == "guard":
        return np.where(a < -0.4, -16.0, v)
    if method == "discount":
        return v + 0.72 * np.minimum(a - 0.25, 0.0)
    if method == "joint":
        return v + a - np.logaddexp(0, np.logaddexp(v, a))
    if method == "soft":
        return v + 0.36 * a.clip(-4.0, 2.0)
    raise ValueError(method)


def score(p, rule):
    v = scores(matrix(p, rule["local"]), rule["window"])
    if rule["style"] == "direct":
        return v - rule["cut"]
    a = scores(matrix(p, rule["scene"]), rule["file"])
    return combine(v, a[boundaries(p)[0]], rule["style"]) - rule["cut"]


def metrics(y, z, present, g, st):
    files = np.maximum.reduceat(z, st) >= 0
    absent = ~present[g]
    return dict(
        file=report(present, files),
        fp_empty=int((absent & (z >= 0)).sum()),
        fn_missed=int((y & ~files[g]).sum()),
    )


def estimate(scene, local, capture=None):
    p = "valid"
    g, st = boundaries(p)
    y, present = truth(p), truth(p, "dog")
    x, b = matrix(p, local), matrix(p, scene)
    chan = groups(p)
    held = {}
    policy = {}

    def single(idx, j, seed):
        tr = np.zeros(len(y), bool)
        tr[idx] = True
        c = tr[st]
        assert np.array_equal(c[g], tr)
        assert not set(chan[tr]) & set(chan[~tr])
        f = fit(
            b[c], present[c], np.ones(c.sum()), np.ones(b.shape[1]) / b.shape[1], 0.012
        )
        a = scores(b, f)[g]
        for mode, q in [("full", 1.0), ("conditional", 0.0)]:
            w = np.where(present[g], 1.0, q)
            coef = fit(x[tr], y[tr], w[tr], np.ones(x.shape[1]) / x.shape[1], 0.006)
            v = scores(x, coef)
            for s in ("direct", "guard", "floor", "discount", "joint", "soft"):
                key = mode + "_" + s
                z = combine(v, a, s)
                cut = threshold(z[tr], y[tr])[0]
                if seed < 0:
                    policy[key] = dict(
                        kind="voicegate13",
                        style=s,
                        local=local,
                        scene=scene if s != "direct" else [],
                        window=coef.tolist(),
                        file=f.tolist() if s != "direct" else [],
                        cut=cut,
                    )
                else:
                    h = held.setdefault(key, np.full((3, len(y)), np.nan))
                    h[seed, j] = z[j] - cut

    for t, s in enumerate([1203, 1213, 1217]):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, test in cv.split(x, y, chan):
            single(tr, test, t)
    single(np.arange(len(y)), None, -1)
    if capture is not None:
        capture.update(held)
    result = {}
    for key, h in held.items():
        assert np.isfinite(h).all()
        z = h.mean(0)
        stats = dict(oof=report(y, z >= 0), repeats=[report(y, r >= 0) for r in h])
        result[key] = dict(
            estimate=stats,
            value=rate(stats),
            details=metrics(y, z, present, g, st),
            rule=policy[key],
        )
    return result


def trial(name, extra):
    test = {
        "lean": LEAN,
        "v13": COMPACT,
        "fine": list(dict.fromkeys(COMPACT + DETAIL + LEAN)),
    }
    if extra:
        test["new"] = list(dict.fromkeys(test["fine"] + extra))
    result = {}
    for k, m in test.items():
        r = estimate(SCENE + ["max/" + v for v in COMPACT], m)
        for s, obj in r.items():
            result[k + "_" + s] = obj
            q = obj["estimate"]["oof"]
            print(
                k,
                s,
                *[round(100 * q[u], 2) for u in ("precision", "recall", "f1")],
                obj["details"]["fp_empty"],
                obj["details"]["fn_missed"],
                flush=True,
            )
    order = sorted(result, key=lambda k: -result[k]["value"])
    eligible = [
        k for k in order if result[k]["value"] >= result[order[0]]["value"] - 0.00055
    ]
    best = min(
        eligible,
        key=lambda k: len(result[k]["rule"]["scene"]) + len(result[k]["rule"]["local"]),
    )
    print("primary", best, result[best]["estimate"]["oof"])
    save(dict(primary=best, order=order, options=result), RES / (name + ".json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="gated13")
    ap.add_argument("--extra", nargs="+", default=[])
    args = ap.parse_args()
    trial(args.name, args.extra)
