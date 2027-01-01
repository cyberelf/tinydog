"""Screen bypass tested with inner cross-fitting of the actual gate failures."""

import argparse
import json
from pathlib import Path

import numpy as np
from candidates43 import build, choose, extension, grid, learn
from check35 import scene
from clean14 import usable
from damage34 import consequences, local
from factor12 import scores, threshold
from groups14 import merge
from learn13 import truth
from learning import report, save
from rank28 import adjust, splits
from record16 import Record
from repeat34 import SEEDS, assigned
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"


def train_split(data, labels, tr, w):
    d, e, (x, _), (v, _) = data
    cy, wy, y = labels
    g, h = d.g, e.g
    a, beta = local(d, (cy & tr)[g], False, False, y)
    b = scores(e.time, beta)
    risk = np.r_[consequences(a, d.st, cy & tr, y & tr[g]), consequences(b, e.st, wy)]
    ca, cb = scene("cal", "anchor", cy, wy, tr, w, risk, d, e)
    q = adjust(a, ca, False)
    r = adjust(b, cb, False)
    cut = threshold(
        q[tr[g]], y[tr[g]], np.maximum.reduceat(r, e.st)[w], wy[w], r[(w & ~wy)[h]]
    )
    u, z = learn(x, v, cy, wy, tr, w)
    return np.column_stack([a - cut, 1.5 * ca + 0.55 - cut, u[g]]), np.column_stack(
        [b - cut, 1.5 * cb + 0.55 - cut, z[h]]
    )


def split_predictions(data, labels, fc, fw):
    # An unordered pair of omitted folds suffices for the two reciprocal
    # inner predictions. Never fit a score on its own group or on the outer fold.
    d, e = data[:2]
    g, h = d.g, e.g
    tmp = [(np.full((len(g), 3), -99.0), np.full((len(h), 3), -99.0)) for _ in range(5)]
    cover = [(np.zeros(len(fc), int), np.zeros(len(fw), int)) for _ in range(5)]
    for i in range(5):
        for j in range(i, 5):
            tr = (fc >= 0) & (fc != i) & (fc != j)
            w = (fw >= 0) & (fw != i) & (fw != j)
            u, z = train_split(data, labels, tr, w)
            for hold, inner in {(i, j), (j, i)}:
                te = fc == inner
                wh = fw == inner
                if (
                    np.any(tr & te)
                    or np.any(w & wh)
                    or np.any(tr & (fc == hold))
                    or np.any(w & (fw == hold))
                ):
                    raise ValueError("fold contamination")
                tmp[hold][0][te[g]] = u[te[g]]
                tmp[hold][1][wh[h]] = z[wh[h]]
                cover[hold][0][te] += 1
                cover[hold][1][wh] += 1
    for i, (a, b) in enumerate(cover):
        if not np.array_equal(a, (fc >= 0).astype(int)) or not np.array_equal(
            b, (fw >= 0).astype(int)
        ):
            raise ValueError("incomplete split")
        yield i, tmp[i]


def scoreset(data, base):
    d, (x, extras) = data
    a, h, r = base.T
    stars = {**extras, "local": a, "learned": r}
    peak = np.maximum.reduceat(a, d.st)[d.g]
    area = np.add.reduceat(expit(a), d.st)[d.g]
    compact = np.column_stack(
        [
            a,
            h.clip(-7, 7),
            r.clip(-7, 7),
            extras["vote"],
            extras["pair"],
            extras["lower"],
            peak,
            np.log1p(area),
            a - peak,
            extras["vote"] - a,
        ]
    )
    broad = np.column_stack([compact, d.time, d.base[d.g], x[d.g]])
    return stars, compact, broad


def fit_secondary(u, v, a, b, tr, w, y, wy, reg, weak, strict):
    i = (
        tr
        & (a[:, 0] >= (-0.15 if strict else -1.3))
        & (a[:, 1] < (1.5 if strict else 4.0))
    )
    j = (
        w
        & (b[:, 0] >= (-0.15 if strict else -1.3))
        & (b[:, 1] < (1.5 if strict else 4.0))
        & ~wy
    )
    x = np.row_stack([u[i], v[j]])
    target = np.r_[y[i], np.zeros(j.sum(), bool)]
    sw = np.r_[np.ones(i.sum()), np.full(j.sum(), weak)]
    mu = x.mean(0)
    sd = x.std(0).clip(0.55)
    if np.unique(target).size != 2:
        raise ValueError("empty outcome")
    model = LogisticRegression(C=reg, solver="lbfgs", max_iter=400, tol=1e-7)

    def design(x):
        return ((x - mu) / sd).clip(-4.0, 4.0)

    model.fit(design(x), target, sample_weight=sw)
    return model.decision_function(design(u)), model.decision_function(design(v))


def analyze(data, groups, verbose):
    d, e, source, aux = data
    fc, fw = groups
    if not np.array_equal(fc >= 0, usable("cal")) or not np.array_equal(
        fw >= 0, usable("weak")
    ):
        raise ValueError("mask")
    cy, wy, y = truth("cal", "dog"), truth("weak", "dog"), truth("cal")
    g, h = d.g, e.g
    ok, wk = fc >= 0, fw >= 0
    z = {}
    zs = {}
    choices = {}
    counts = []
    for i, (a, b) in split_predictions(data, (cy, wy, y), fc, fw):
        train = (ok & (fc != i))[g]
        w = (wk & (fw != i))[h]
        held = fc[g] == i
        wh = fw[h] == i
        ma, hi = a[:, :2].T
        mb, hj = b[:, :2].T
        select = train & (ma >= 0) & (hi < 0)
        weak = w & (mb >= 0) & (hj < 0)
        counts.append(
            [
                int((select & y).sum()),
                int((select & ~y).sum()),
                int((weak & ~wy[h]).sum()),
            ]
        )
        sa, short, long = scoreset((d, source), a)
        sb, vshort, vlong = scoreset((e, aux), b)

        def commit(label, ec, ew, cut, *, held=held, ma=ma, hi=hi, wh=wh, mb=mb, hj=hj):
            zv = z.setdefault(label, np.full(len(y), np.nan))
            zm = zs.setdefault(label, np.full(len(h), np.nan))
            zv[held] = np.minimum(ma, np.maximum(hi, ec - cut))[held]
            zm[wh] = np.minimum(mb, np.maximum(hj, ew - cut))[wh]
            choices.setdefault(label, []).append(float(cut))

        commit("anchor", hi, hj, 0.0)
        commit("open", ma, mb, 0.0)
        for key, (k, pen, expand, cost) in grid().items():
            if k in ("off", "all"):
                continue
            ec = sa[k] + pen * np.minimum(hi, 0)
            ew = sb[k] + pen * np.minimum(hj, 0)
            if expand:
                ec, ew = extension(ec, d), extension(ew, e)
            cut = choose(ec, ew, select, weak, y, wy[h], cost)
            commit(key, ec, ew, cut)
        for key, ac, aw, reg, weight, tight in [
            ("compact", short, vshort, 0.16, 0.42, False),
            ("narrow", short, vshort, 0.16, 0.42, True),
            ("full", long, vlong, 0.022, 0.42, False),
            ("precise", long, vlong, 0.022, 1.0, False),
            ("relaxed", long, vlong, 0.035, 0.18, True),
        ]:
            ec, ew = fit_secondary(ac, aw, a, b, train, w, y, wy[h], reg, weight, tight)
            commit(key + "_fixed", ec, ew, 0.0)
            commit(key + "_adapt", ec, ew, choose(ec, ew, select, weak, y, wy[h], 1.0))
    out = {}
    preds = {}
    if verbose:
        print("inner counts", counts, flush=True)
    for k, u in z.items():
        v = zs[k]
        if not np.array_equal(np.isfinite(u), ok[g]) or not np.array_equal(
            np.isfinite(v), wk[h]
        ):
            raise ValueError("scores")
        for t in [z, zs]:
            if ((t[k] >= 0) & (t["open"] < 0)).any() or (
                (t[k] < 0) & (t["anchor"] >= 0)
            ).any():
                raise ValueError("decision")
        r = report(y[ok[g]], u[ok[g]] >= 0)
        clip = np.maximum.reduceat(v, e.st)
        s = report(wy[wk], clip[wk] >= 0)
        neg = int(((v >= 0) & (wk & ~wy)[h]).sum())
        missed = int(((np.maximum.reduceat(u, d.st) < 0) & cy & ok).sum())
        out[k] = {
            "cal": r,
            "weak": s,
            "negative_windows": neg,
            "missed": missed,
            "cuts": choices[k],
        }
        preds[k] = u
        preds["weak_" + k] = clip
        if verbose:
            print(
                k, r["tp"], r["fp"], r["fn"], missed, s["fp"], s["fn"], neg, flush=True
            )
    return out, preds, counts


def fit():
    data = build()
    out, pred, c = analyze(data, splits("cal")[0], True)
    from candidates43 import MODELS as OLD

    with np.load(OLD / "rescue43.npz") as old:
        for k in ["anchor", "open", "weak_anchor", "weak_open"]:
            if not np.allclose(pred[k], old[k], equal_nan=True):
                raise ValueError("original changed")
    save({"cases": out, "inner": c}, RES / "nested44.json")
    np.savez(MODELS / "nested44.npz", **pred)


def verify():
    obj = Record(ROOT)
    pairs = []
    with np.load(MODELS / "nested44.npz") as pred:
        cases = json.loads((RES / "nested44.json").read_text())["cases"]
        for name in cases:
            for p, tag in [("cal", name), ("weak", "weak_" + name)]:
                obj.put(p, name, pred[tag], ["nested44", "cases", name, p])
                if name in (
                    "local",
                    "learned",
                    "full_fixed",
                    "narrow_fixed",
                    "relaxed_fixed",
                    "compact_adapt",
                ):
                    pairs.append((p, "anchor", name))
    obj.finish()
    run(ROOT, pairs, "intervals44")


def repeat():
    data = build()
    out = {}
    for seed in SEEDS:
        groups = merge(assigned("cal", seed), assigned("weak", seed + 100))
        stats, _, _ = analyze(data, groups, False)
        for k, r in stats.items():
            out.setdefault(k, []).append(
                [
                    r["cal"]["tp"],
                    r["cal"]["fp"],
                    r["cal"]["fn"],
                    r["missed"],
                    r["weak"]["fp"],
                    r["weak"]["fn"],
                    r["negative_windows"],
                ]
            )
        print(
            seed,
            stats["anchor"]["cal"]["fp"],
            stats["compact_fixed"]["cal"]["fp"],
            flush=True,
        )
    summary = {}
    for k, values in out.items():
        delta = np.asarray(values) - np.asarray(out["anchor"])
        win = delta[:, 0] > delta[:, 1]
        low = (delta[:, 4:] <= 0).all(1)
        summary[k] = {
            "counts": values,
            "mean_change": delta.mean(0).tolist(),
            "wins": int(win.sum()),
            "stable": int((win & low).sum()),
        }
        print(
            "repeat",
            k,
            delta.mean(0),
            int(win.sum()),
            int((win & low).sum()),
            flush=True,
        )
    save(
        {
            "results": summary,
            "columns": [
                "tp",
                "fp",
                "fn",
                "missed",
                "weak_fp",
                "weak_fn",
                "negative_windows",
            ],
            "seeds": SEEDS,
        },
        RES / "repeat44.json",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+", choices=("fit", "record", "repeat"))
    for k in ap.parse_args().tasks:
        {"fit": fit, "record": verify, "repeat": repeat}[k]()
