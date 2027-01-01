"""Calibrate audio evidence inside channel folds, keeping V76 as a fixed comparison."""

import numpy as np
import torch
from basis83 import RES, ROOT
from blend76 import STORE
from fit12 import boundaries
from learn13 import truth
from learning import report, save, threshold
from multi83 import Recordings
from rank28 import splits
from record16 import Record
from scipy.special import logsumexp
from train83 import ORDER, output
from uncertainty19 import run


def raw(data, mode):
    a, b = output(data, mode)
    if mode == "plain":
        return a[:, 0], b[:, 0]

    def joint(x):
        # The subclasses can co-occur. Use their scores only as a second view of the union.
        z = logsumexp(np.column_stack([x[:, 1], x[:, 2], x[:, 1] + x[:, 2]]), axis=1)
        return 0.72 * x[:, 0] + 0.28 * z

    return joint(a), joint(b)


def bank(data):
    values = {k: raw(data, k) for k in ORDER}
    for key, keys in [("routed", ["attention", "brief", "hard"]), ("average", ORDER)]:
        values[key] = tuple(
            np.mean(v, 0) for v in zip(*(values[k] for k in keys), strict=True)
        )
    return values


def adjust(z, local, scene, g, n):
    x = local.clip(-6.0, 6.0)
    q = scene[g].clip(-4.0, 4.0)
    brief = n[g] <= 80000
    disagreement = (x >= 0) != (z >= 0)
    both = (x >= 0) == (q >= 0)
    certain = (abs(x) > 1.0) & (abs(q) > 1.0)
    m = 0.23 * x + 0.12 * q
    return dict(
        single=local,
        local=z + 0.26 * x,
        scene=z + 0.18 * q,
        pair=z + m,
        brief=z + np.where(brief, m, 0.0),
        targeted=z
        + np.where(brief & both & disagreement & certain, 0.45 * x + 0.20 * q, 0.0),
        confirm=z + np.where(both & disagreement & certain, m, 0.0),
        support=z + np.where((x > 1.0) & (q > 1.0) & (z < 0), m, 0.0),
        suppress=z + np.where((x < -1.0) & (q < -1.0) & (z >= 0), m, 0.0),
    )


def oof(values, y, cy, g):
    folds = splits("valid")
    out = {}
    rules = {}
    for name, (a, b) in values.items():
        u = np.zeros((len(folds), len(a)))
        v = np.zeros((len(folds), len(b)))
        for i, (fc, _) in enumerate(folds):
            if fc.min() < 0:
                raise ValueError("coverage")
            for j in range(5):
                sel = fc != j
                u[i, ~sel[g]] = a[~sel[g]] - threshold(a[sel[g]], y[sel[g]])[0]
                v[i, ~sel] = b[~sel] - threshold(b[sel], cy[sel])[0]
        out[name] = (u.mean(0), v.mean(0))
        rules[name] = [threshold(a, y)[0], threshold(b, cy)[0]]
    return out, rules


def grade():
    p = "valid"
    data = Recordings(p)
    vals = bank(data)
    y = truth(p)
    cy = truth(p, "dog")
    g, st = boundaries(p)
    folds, rules = oof(vals, y, cy, g)
    with np.load(STORE / "valid.npz") as f:
        z = f["either"]
    results = {"v76": z}
    pairs = []
    for name, (a, b) in folds.items():
        for k, r in adjust(z, a, b, g, data.samples).items():
            tag = name + "_" + k
            results[tag] = r
            if k == "pair" or (
                name == "routed" and k in ("targeted", "brief", "confirm")
            ):
                pairs.append((p, "v76", tag))
    pairs.extend([(p, "plain_single", k + "_single") for k in ORDER[1:]])
    report_all = {}
    for key, r in results.items():
        if not np.isfinite(r).all():
            raise ValueError("coverage")
        h = report(y, r >= 0)
        report_all[key] = dict(
            total=h, presence=report(cy, np.maximum.reduceat(r, st) >= 0)
        )
        print(
            key,
            h["tp"],
            h["fp"],
            h["fn"],
            round(100 * h["precision"], 2),
            round(100 * h["recall"], 2),
            flush=True,
        )
    save(report_all, RES / "valid83.json")
    save(rules, RES / "cuts83.json")
    w = Record(ROOT)
    for k, r in results.items():
        w.put(p, k, r, ["valid83", k, "total"])
    w.finish()
    run(ROOT, pairs, "intervals83")
    np.savez("local83.npz", **results)


if __name__ == "__main__":
    torch.set_num_threads(2)
    grade()
