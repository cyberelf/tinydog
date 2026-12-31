"""Pairwise ranking within a recording and grouped cross-fitting of a stack.
Never feed any threshold chosen on development data as an input feature.
"""

import argparse
from dataclasses import dataclass
from time import strftime

import numpy as np
from aggregate14 import FILE, TIME, TIMES, fold_data, prior
from agreement28 import FAMILIES, MODELS, RES, reference, subsets
from combine11 import groups
from factor12 import fit as gatefit
from factor12 import scores
from factor12 import threshold as homecut
from factor13 import collect
from fit12 import boundaries, load
from gated15 import PRESENCE, REFERENCE
from learn13 import truth
from learning import report, save, threshold
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from voicegate13 import matrix


@dataclass
class Data:
    g: np.ndarray
    st: np.ndarray
    v: np.ndarray
    a: np.ndarray
    base: np.ndarray
    family: np.ndarray
    length: np.ndarray


def create(p):
    voice = p in ("valid", "test")
    g, st = boundaries(p)
    if voice:
        filekeys = PRESENCE + ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        a = matrix(p, filekeys)
        core = matrix(p, REFERENCE)
        broad = FAMILIES["valid"]
    else:
        a = collect(p, FILE)
        core = collect(p, TIME + TIMES["full"])
        broad = FAMILIES["cal"]
    tags = np.column_stack(
        [
            np.column_stack([load(p, k) for k in names]).clip(-7.0, 7.0).mean(1)
            for names in broad.values()
        ]
    ).astype("d")
    energy = load(p, "yam")
    if len(tags) != len(g) or len(a) != len(st) or len(energy) != len(g):
        raise ValueError("grid not aligned")
    signal = np.column_stack(
        [
            energy[:, 0],
            energy[:, 36],
            energy[:, 40],
            energy[:, 69:76].max(1),
            energy[:, 74],
            energy[:, 75],
            energy[:, 76:81].max(1),
        ]
    )
    return Data(g, st, signal, a, core, tags, np.bincount(g))


def adjacent(x, d):
    g, st = d.g, d.st
    i = np.arange(len(g))

    def other(k):
        return x[np.minimum(st[g] + d.length[g] - 1, np.maximum(st[g], i + k))]

    return other(-2), other(-1), other(1), other(2)


def context(d, x):
    # Consensus levels (log odds) and their local or file-wide contrasts.
    m = x.mean(1)
    std = x.std(1)
    a, left, right, b = adjacent(m, d)
    high = np.maximum.reduceat(m, d.st)[d.g]
    low = np.minimum.reduceat(m, d.st)[d.g]
    avg = np.add.reduceat(m, d.st)[d.g] / d.length[d.g]
    grad = np.column_stack(
        [m - avg, high - m, m - low, std, x.min(1) - m, x.max(1) - m]
    )
    neighbor = np.column_stack(
        [
            np.minimum(left, right),
            np.maximum(left, right),
            np.minimum(a, b),
            np.maximum(a, b),
            abs(left - right),
            abs(m - 0.5 * (left + right)),
        ]
    )
    spread = high - low
    s = expit(-np.abs(m))
    present = np.column_stack(
        [
            avg,
            high,
            low,
            spread,
            s * spread,
            s * (m - avg),
            s * (np.maximum(left, right) - m),
            s * std,
        ]
    )
    v = np.sqrt(d.v)
    signals = np.column_stack([v, (v - 0.3) * s[:, None]])
    return np.column_stack(
        [0.35 * grad, 0.22 * neighbor, 0.25 * present, 0.7 * signals]
    )


def comparisons(g, y):
    # Equal total weight for each clip with both classes.
    pos = []
    neg = []
    weights = []
    for i in np.unique(g):
        u = np.flatnonzero((g == i) & y)
        v = np.flatnonzero((g == i) & ~y)
        if not len(u) or not len(v):
            continue
        a = np.repeat(u, len(v))
        b = np.tile(v, len(u))
        pos.extend(a)
        neg.extend(b)
        weights.extend(np.full(len(a), 1.0 / len(a)))
    w = np.asarray(weights)
    if not len(w):
        raise ValueError("no mixed recording")
    return np.array(pos), np.array(neg), w / w.sum()


def fit(x, y, g, w, initial, bound, penalty, pair=0.0, robust=0.0):
    w = w / w.sum()
    mu = np.r_[0.0, initial]
    box = (
        [(-4.0, 4.0)] + [(0.0, 1.75)] * bound + [(-1.25, 1.25)] * (len(initial) - bound)
    )
    lam = np.r_[
        0.00016, np.full(bound, penalty), np.full(len(initial) - bound, penalty * 1.6)
    ]
    if pair:
        i, j, v = comparisons(g, y)
        dx = np.ascontiguousarray(x[i] - x[j])

    def f(q):
        z = x @ q[1:] + q[0]
        likelihood = np.logaddexp(0, z) - y * z
        prob = expit(z)
        cost = likelihood @ w
        diff = (prob - y) * w
        if robust:
            # Downweight examples at odds with the observation as a mixture objective.
            p = prob * y + (1 - prob) * (~y)
            gap = (1.0 - 2.0 * robust) * p + robust
            cost = -np.log(gap) @ w
            diff *= (1.0 - 2.0 * robust) * p / gap
        grad = np.r_[diff.sum(), x.T @ diff]
        if pair:
            r = dx @ q[1:]
            cost += pair * (np.logaddexp(0.0, -r) @ v)
            grad[1:] -= pair * (dx.T @ (v * expit(-r)))
        step = q - mu
        return cost + lam @ (step**2), grad + 2 * lam * step

    res = minimize(
        f,
        mu,
        jac=True,
        method="L-BFGS-B",
        bounds=box,
        options={"ftol": 1.0e-10, "maxiter": 280},
    )
    if not res.success or not np.isfinite(res.x).all():
        raise ValueError(res.message)
    return res.x


def variants():
    return {
        "anchor": ("core", False, 0.0, 0.0, 0.007),
        "group": ("family", False, 0.0, 0.0, 0.007),
        "joined": ("all", False, 0.0, 0.0, 0.007),
        "paired": ("all", False, 0.65, 0.0, 0.007),
        "strongrank": ("all", False, 2.0, 0.0, 0.007),
        "neighborhood": ("all", True, 0.0, 0.0, 0.012),
        "support": ("all", True, 0.65, 0.0, 0.012),
        "noise": ("all", True, 0.0, 0.065, 0.012),
        "sparse": ("all", True, 0.4, 0.03, 0.003),
        "resistant": ("core", True, 0.65, 0.025, 0.020),
    }


def features(d, recipe):
    kind, extra, *_ = recipe
    bank = {
        "core": d.base,
        "family": d.family,
        "all": np.column_stack([d.base, d.family]),
    }
    x = bank[kind]
    h = x.shape[1]
    if extra:
        x = np.column_stack([x, context(d, x)])
    start = np.zeros(x.shape[1])
    start[:h] = 1.0 / h
    return x, h, start


def train_gate(d, u, voice, f, aux, cy, wy):
    if voice:
        return gatefit(
            d.a[u], cy[u], np.ones(u.sum()), np.ones(d.a.shape[1]) / d.a.shape[1], 0.012
        )
    mask = np.r_[u, f]
    X = np.vstack([d.a, aux.a])[mask]
    weights = np.r_[np.full(len(u), 1.15), np.ones(len(f))][mask]
    return gatefit(X, np.r_[cy, wy][mask], weights, prior(FILE, "clip"), 0.005)


def adjust(z, clip, voice):
    return (
        z + 0.36 * clip.clip(-4.0, 2.0) if voice else np.minimum(z, 1.5 * clip + 0.55)
    )


def splits(p):
    if p == "valid":
        g, st = boundaries(p)
        y = truth(p)
        chan = groups(p)
        folds = []
        for seed in (1203, 1213, 1217):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            arr = np.full(len(y), -1)
            for i, (tr, te) in enumerate(cv.split(g, y, chan)):
                if set(chan[tr]) & set(chan[te]):
                    raise ValueError("channel leakage")
                arr[te] = i
            if not np.array_equal(arr[st][g], arr) or (arr < 0).any():
                raise ValueError("bad fold")
            folds.append((arr[st], None))
        return folds
    if p != "cal":
        raise ValueError("development splits only")
    return [tuple(fold_data()[-2:])]


def evaluate(p):
    voice = p == "valid"
    d = create(p)
    aux = None if voice else create("weak")
    ok, y, g, _st, masks = subsets(p)
    cy = truth(p, "dog")
    wy = None if voice else truth("weak", "dog")
    folds = splits(p)
    cache = {}
    for i, (fc, fw) in enumerate(folds):
        for k in range(5):
            tr = (fc >= 0) & (fc != k)
            held = fc == k
            w = None if voice else (fw >= 0) & (fw != k)
            theta = train_gate(d, tr, voice, w, aux, cy, wy)
            za = scores(d.a, theta)[g]
            wb = None if voice else scores(aux.a, theta)[aux.g]
            cache[i, k] = (tr[g], held[g], w, za, wb)
    ref = reference(p)
    out = {}
    arrays = {}
    for name, spec in variants().items():
        x, h, init = features(d, spec)
        if not voice:
            wx = features(aux, spec)[0]
        pred = np.full((len(folds), len(y)), np.nan)
        cuts = []
        for (i, k), (tr, held, w, gate, bonus) in cache.items():
            mask = tr & cy[g]
            par = fit(
                x[mask],
                y[mask],
                g[mask],
                np.ones(mask.sum()),
                init,
                h,
                spec[4],
                spec[2],
                spec[3],
            )
            score = adjust(scores(x, par), gate, voice)
            if voice:
                cut = threshold(score[tr], y[tr])[0]
            else:
                z = adjust(scores(wx, par), bonus, False)
                peak = np.maximum.reduceat(z, aux.st)
                cut = homecut(score[tr], y[tr], peak[w], wy[w], z[(w & ~wy)[aux.g]])
            pred[i, held] = score[held] - cut
            cuts.append(float(cut))
        final = pred.mean(0)
        if not np.array_equal(np.isfinite(final), ok):
            raise ValueError("incomplete")
        arrays[name] = final
        result = report(y[ok], final[ok] >= 0)
        result_masks = {
            s: int((ok & t & ((final >= 0) != y)).sum()) for s, t in masks.items()
        }
        if sum(result_masks.values()) != result["fp"] + result["fn"]:
            raise ValueError("bad totals")
        changes = {
            "fixed": int((ok & ((final >= 0) == y) & ((ref >= 0) != y)).sum()),
            "added": int((ok & ((final >= 0) != y) & ((ref >= 0) == y)).sum()),
        }
        out[name] = {
            "recipe": spec,
            "score": result,
            "counts": result_masks,
            "changes": changes,
            "cuts": cuts,
        }
        print(
            p,
            name,
            result["tp"],
            result["fp"],
            result["fn"],
            *[round(100 * result[k], 2) for k in ("precision", "recall", "f1")],
            list(result_masks.values()),
            strftime("%T"),
            flush=True,
        )
    save(out, RES / (p + "_rank28.json"))
    np.savez(MODELS / (p + "_rank28.npz"), **arrays)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["cal", "valid"])
    for p in ap.parse_args().parts:
        evaluate(p)
