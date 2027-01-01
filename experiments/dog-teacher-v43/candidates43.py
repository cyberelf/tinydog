"""Let short, credible local detections survive a negative recording screen.

For this experiment a rescue is only possible if local activity already met the
original cutoff. Both reference branches and all threshold choices use training
folds. The weak subset supplies file labels and no event times.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from agreement28 import reference
from check35 import scene
from clean14 import usable
from damage34 import cues, folds
from factor12 import threshold
from fit12 import load
from groups14 import merge
from learn13 import truth
from learning import report, save
from rank28 import adjust
from record16 import Record
from repeat34 import SEEDS, assigned
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def local_bank(p, d):
    names = [
        "w14_all",
        "w14_near",
        "w14_aux",
        "w19_review",
        "w24_light",
        "w25more_direct",
        "w26_cat_negative",
        "w27room_full",
        "w29_condition",
        "w31_weighted",
        "w33_signed",
        "w39_guard",
    ]
    panel = np.column_stack([load(p, k) for k in names]).clip(-7.0, 7.0)
    if len(panel) != len(d.g):
        raise ValueError("shape")
    return panel


def peaks(x, d):
    y = x.mean(1)
    med = np.median(x, 1)
    dev = x.std(1)
    peak = np.maximum.reduceat(x, d.st)
    a = np.maximum.reduceat(y, d.st)
    b = np.maximum.reduceat(med, d.st)
    n = np.bincount(d.g)
    support = np.add.reduceat(expit(y), d.st)
    j = np.arange(len(y))
    left = np.maximum(j - 1, d.st[d.g])
    right = np.minimum(j + 1, (d.st + n - 1)[d.g])
    pair = np.minimum(
        y,
        np.maximum(
            np.where(j == left, -9, y[left]), np.where(j == right, -9, y[right])
        ),
    )
    low = np.maximum.reduceat(pair, d.st)
    summary = np.column_stack(
        [
            peak,
            a,
            b,
            low,
            np.log1p(support),
            support / n,
            np.add.reduceat(y, d.st) / n,
            np.add.reduceat(dev, d.st) / n,
        ]
    )
    return summary, {
        "vote": med,
        "lower": med - 0.5 * dev,
        "pair": pair,
        "peak": a[d.g],
    }


def learn(ac, aw, cy, wy, tr, w):
    train = np.row_stack([ac[tr], aw[w]])
    y = np.r_[cy[tr], wy[w]]
    norm = train.mean(0), train.std(0).clip(0.20)

    def scale(x):
        return (x - norm[0]) / norm[1]

    clf = LogisticRegression(C=0.16, solver="lbfgs", max_iter=600, tol=1e-7)
    clf.fit(scale(train), y)
    return clf.decision_function(scale(ac)), clf.decision_function(scale(aw))


def grid():
    # Evidence source, file-gate penalty, extension radius, cost per false window.
    rules = {"anchor": ("off", 0.0, 0, 0.0), "open": ("all", 0.0, 0, 0.0)}
    for k in ("local", "peak", "pair", "vote", "lower", "learned"):
        rules[k] = (k, 0.25, 0, 1.0)
        rules[k + "_careful"] = (k, 0.45, 0, 2.0)
        rules[k + "_near"] = (k, 0.25, 1, 1.0)
    return rules


def extension(u, d):
    idx = np.arange(len(u))
    prev = np.maximum(idx - 1, d.st[d.g])
    last = np.r_[d.st[1:], len(u)] - 1
    nxt = np.minimum(idx + 1, last[d.g])
    return np.maximum.reduce([u, u[prev], u[nxt]])


def choose(a, b, good, weak, labels, dy, cost):
    # Upper bound on admissible steps and the no-rescue candidate are common
    # to all folds. A wider plateau is preferred to an isolated training spike.
    cuts = np.arange(-3.0, 8.001, 0.1)

    def count(v):
        return len(v) - np.searchsorted(np.sort(v), cuts)

    tp = count(a[good & labels])
    fp = count(a[good & ~labels])
    off = count(b[weak & ~dy])
    benefit = tp - cost * (fp + 0.42 * off)
    smoothed = np.convolve(benefit, np.ones(7) / 7, "valid")
    if smoothed.max() < 1.0:
        return 100.0
    return float(cuts[3 + len(smoothed) - 1 - np.argmax(smoothed[::-1])])


def build():
    d = cues("cal")
    e = cues("weak")
    return d, e, peaks(local_bank("cal", d), d), peaks(local_bank("weak", e), e)


def analyze(data, custom=None):
    d, e, (x, local), (v, extra) = data
    cy = truth("cal", "dog")
    wy = truth("weak", "dog")
    y = truth("cal")
    g = d.g
    h = e.g
    ok = usable("cal")
    wk = usable("weak")
    cases = grid()
    z = {k: np.full(len(y), np.nan) for k in cases}
    zs = {k: np.full(len(h), np.nan) for k in cases}
    shifts = {k: [] for k in cases}
    for _, _, tr, te, w, wh, risk, a, b in folds("cal", d, e, custom):
        ca, cb = scene("cal", "anchor", cy, wy, tr, w, risk, d, e)
        q = adjust(a, ca, False)
        r = adjust(b, cb, False)
        cut = threshold(
            q[tr[g]], y[tr[g]], np.maximum.reduceat(r, e.st)[w], wy[w], r[(w & ~wy)[h]]
        )
        train, wt = tr[g], w[h]
        ma, mb = a - cut, b - cut
        hi, hj = 1.5 * ca + 0.55 - cut, 1.5 * cb + 0.55 - cut
        select = train & (ma >= 0) & (hi < 0)
        weak = wt & (mb >= 0) & (hj < 0)
        pred, other = learn(x, v, cy, wy, tr, w)
        sa = {**local, "local": ma, "learned": pred[g]}
        sb = {**extra, "local": mb, "learned": other[h]}
        for name, (k, pen, expand, cost) in cases.items():
            t = 0.0
            if k == "off":
                u, o = q - cut, r - cut
            elif k == "all":
                u, o = ma, mb
            else:
                ec = sa[k] + pen * np.minimum(hi, 0)
                ew = sb[k] + pen * np.minimum(hj, 0)
                if expand:
                    ec = extension(ec, d)
                    ew = extension(ew, e)
                t = choose(ec, ew, select, weak, y, wy[h], cost)
                u = np.maximum(q - cut, np.minimum(ma, ec - t))
                o = np.maximum(r - cut, np.minimum(mb, ew - t))
            z[name][te[g]] = u[te[g]]
            zs[name][wh[h]] = o[wh[h]]
            shifts[name].append(t)
    if custom is None and not np.allclose(
        z["anchor"], reference("cal"), equal_nan=True
    ):
        raise ValueError("reference")
    table = {}
    scores = {}
    for name in cases:
        u = z[name]
        o = zs[name]
        pred = np.maximum.reduceat(o, e.st)
        if not np.array_equal(np.isfinite(u), ok[g]) or not np.array_equal(
            np.isfinite(o), wk[h]
        ):
            raise ValueError("coverage")
        for panel in [z, zs]:
            a = panel[name] >= 0
            if (a & (panel["open"] < 0)).any() or (~a & (panel["anchor"] >= 0)).any():
                raise ValueError("outside rescue set")
        lost = (np.maximum.reduceat(u, d.st) < 0) & cy & ok
        r = report(y[ok[g]], u[ok[g]] >= 0)
        l = report(wy[wk], pred[wk] >= 0)
        neg = int(((o >= 0) & (wk & ~wy)[h]).sum())
        table[name] = {
            "cal": r,
            "weak": l,
            "negative_windows": neg,
            "missed_files": int(lost.sum()),
            "recipe": cases[name],
            "cut": shifts[name],
        }
        scores[name] = u
        scores["weak_" + name] = pred
        if custom is None:
            print(
                name,
                *[r[k] for k in ("tp", "fp", "fn")],
                int(lost.sum()),
                l["fp"],
                l["fn"],
                neg,
                flush=True,
            )
    return table, scores


def run_main():
    table, z = analyze(build())
    save(table, RES / "rescue43.json")
    np.savez(MODELS / "rescue43.npz", **z)


def verify():
    rec = Record(ROOT)
    pairs = []
    with np.load(MODELS / "rescue43.npz") as q:
        for name in grid():
            for p, label in [("cal", name), ("weak", "weak_" + name)]:
                rec.put(p, name, q[label], ["rescue43", name, p])
                if name in ("local", "lower", "pair", "learned", "open"):
                    pairs.append((p, "anchor", name))
    rec.finish()
    run(ROOT, pairs, "intervals43")


def repeat():
    from rank28 import splits

    data = build()
    records, _ = analyze(data, splits("cal")[0])
    if json.loads(json.dumps(records)) != json.loads(
        (RES / "rescue43.json").read_text()
    ):
        raise ValueError("repeat")
    table = {k: [] for k in grid()}
    for seed in SEEDS:
        group = merge(assigned("cal", seed), assigned("weak", seed + 100))
        d, _ = analyze(data, group)
        for k, row in d.items():
            table[k].append(
                [
                    row["cal"]["tp"],
                    row["cal"]["fp"],
                    row["cal"]["fn"],
                    row["missed_files"],
                    row["weak"]["fp"],
                    row["weak"]["fn"],
                    row["negative_windows"],
                ]
            )
    summary = {}
    for k, nums in table.items():
        a = np.asarray(nums) - np.asarray(table["anchor"])
        wins = a[:, 0] > a[:, 1]
        summary[k] = {
            "mean_delta": a.mean(0).tolist(),
            "fewer_window_errors": int(wins.sum()),
            "fewer_without_weak_cost": int((wins & (a[:, 4:] <= 0).all(1)).sum()),
            "counts": nums,
        }
        print("repeat", k, np.round(a.mean(0), 2), int(wins.sum()), flush=True)
    save(
        {
            "seeds": SEEDS,
            "results": summary,
            "columns": [
                "tp",
                "fp",
                "fn",
                "missed",
                "weak_fp",
                "weak_fn",
                "weak_negative_windows",
            ],
        },
        RES / "repeat43.json",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", choices=["fit", "record", "repeat"])
    for name in ap.parse_args().jobs:
        {"fit": run_main, "record": verify, "repeat": repeat}[name]()
