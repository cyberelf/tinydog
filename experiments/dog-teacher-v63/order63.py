"""Compare ordering and actual mistakes on the same development file pairs."""

import argparse

import numpy as np
from clean14 import usable
from compare21 import single
from fit12 import boundaries, load
from learn13 import truth
from learning import save
from rank63 import BRANCHES, MODES, RES


def compare(branch):
    p, _ = BRANCHES[branch]
    g, st = boundaries(p)
    y = truth(p)
    valid = usable(p)
    same = []
    for i, j in enumerate(st):
        if not valid[i]:
            continue
        u = np.flatnonzero(g == i)
        pos = u[y[u]]
        neg = u[~y[u]]
        if len(pos) * len(neg):
            same.append((np.repeat(pos, len(neg)), np.tile(neg, len(pos))))
    a, b = [np.concatenate(t) for t in zip(*same, strict=True)]
    if not (g[a] == g[b]).all():
        raise ValueError("crossed")
    result = {}
    for label, ok in [
        ("all", np.ones(len(a), bool)),
        ("neighbors", np.abs(a - b) == 1),
    ]:
        i, j = a[ok], b[ok]
        q, h = np.unique(g[i], return_inverse=True)
        counts = np.bincount(h)
        answer = {}
        for mode in MODES:
            key = branch + "_" + mode
            z = load(p, key)
            pred = single(p, key)
            diff = z[i] - z[j]
            # Every recording necessarily has a single, common threshold.
            np.testing.assert_allclose(pred[i] - pred[j], diff, rtol=1e-5, atol=1.0e-5)
            bad = (diff < 0) + 0.5 * (diff == 0)
            wrong = ~((pred[i] >= 0) & (pred[j] < 0))
            r = dict(
                misordered=float(bad.sum()),
                incorrect_joint=int(wrong.sum()),
                average_rate=float(np.mean(np.bincount(h, weights=bad) / counts)),
            )
            answer[mode] = r
            print(
                branch,
                label,
                mode,
                len(i),
                r["misordered"],
                r["incorrect_joint"],
                round(r["average_rate"], 5),
                flush=True,
            )
        result[label] = dict(files=len(q), pairs=len(i), modes=answer)
    save(result, RES / (branch + "_order.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branches", nargs="+", choices=BRANCHES)
    for b in ap.parse_args().branches:
        compare(b)
