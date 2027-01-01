"""Compare local and global ATST-SED outputs with other pre-trained event detectors."""

import argparse

import numpy as np
from assets70 import RES
from atst70 import DOG
from clean14 import usable
from clock32 import mapping
from contrast64 import cells, summary
from encode70 import read
from fit12 import boundaries
from learn13 import truth
from learning import save
from scipy.special import expit
from sklearn.metrics import average_precision_score


def align(x, m):
    return np.column_stack([summary(x, m), summary(x, m, True)])


def pooled(p):
    m = mapping(p).owner[:, ::2]
    a, b = read(p)
    return m, a.astype("f"), b.astype("f")[np.nonzero(m)[0]]


def features(p, k):
    m, x, y = pooled(p)
    if k in ("single", "all", "dog"):
        keys = {"single": [DOG], "all": list(range(10)), "dog": [DOG, 2, 8]}[k]
        return np.column_stack([summary(x[:, :, keys], m), y[:, keys]])
    if k == "context":
        g, st = boundaries(p)
        main = align(x, m)
        drift = main - np.maximum.reduceat(main, st)[g]
        ix = np.arange(len(g))
        lo = np.maximum(st[g], ix - 1)
        hi = np.minimum(np.r_[st[1:], len(g)][g] - 1, ix + 1)
        return np.column_stack(
            [main, y, drift, main[lo], main[hi], main - main[lo], main - main[hi]]
        )
    if k == "shape":
        z = x[..., DOG]
        out = []
        weights = cells()
        for h in range(19):
            f = z[:, weights[h] > 0]
            a = np.column_stack(
                [
                    np.quantile(f, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T,
                    f.max(1),
                    f.std(1),
                    f.argmax(1) / f.shape[1],
                    f[:, :4].mean(1),
                    f[:, -4:].mean(1),
                    expit(f).mean(1),
                    np.vstack([(f > level).mean(1) for level in [-4, -2, 0, 2]]).T,
                ]
            )
            out.append(a)
        return np.column_stack([np.stack(out, axis=1)[m], align(x[:, :, [DOG]], m), y])
    raise ValueError(k)


def diagnose(p):
    g, st = boundaries(p)
    ok = usable(p)
    label = truth(p)
    cy = truth(p, "dog")
    m, x, y = pooled(p)
    z = align(x[:, :, [DOG]], m)
    rows = {}
    for i, k in enumerate(("mean", "peak", "smooth_mean", "smooth_peak", "weak")):
        v = z[:, i] if i < 4 else y[:, DOG]
        scores = {}
        for tag, lab, a, keep in [
            ("all", label, v, ok[g]),
            ("positive_file", label, v, (ok & cy)[g]),
            ("recording", cy, np.maximum.reduceat(v, st), ok),
        ]:
            s = a[keep]
            t = lab[keep]
            scores[tag] = dict(
                ap=float(average_precision_score(t, s)),
                tp=int((t & (s >= 0)).sum()),
                fp=int((~t & (s >= 0)).sum()),
                fn=int((t & (s < 0)).sum()),
            )
        rows[k] = scores
        print(p, k, *(round(r["ap"], 5) for r in scores.values()), flush=True)
    save(rows, RES / (p + "_ranking70.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal"])
    for p in ap.parse_args().parts:
        diagnose(p)
