"""Lock base regularization before testing for independent incremental evidence.
A separate coefficient allows a new model to identify a confounder. A zero
increment leaves the original scores, calibration, and all decisions intact.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from agreement28 import reference
from check35 import scene
from clean14 import usable
from damage34 import cues, folds
from factor12 import threshold as homecut
from factor13 import collect
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust
from record16 import Record
from scipy.optimize import minimize
from scipy.special import expit
from switch18 import styles
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"


def panels(voice):
    p = "b" if voice else "w"
    gate = "b27" if voice else "w27room"
    ref = [p + "39_guard"]
    track = [p + "39_" + k for k in ("raw", "attend", "tracks", "guard", "only")] + [
        gate + "_" + k for k in ("addon", "normal", "full", "stems")
    ]
    others = [p + "29_lang" + str(i) for i in range(4)] + [
        p + k
        for k in ("29_condition", "31_weighted", "31_coupled", "33_signed", "33_edge")
    ]
    return {"guard": ref, "tracks": track, "context": others, "all": track + others}


def variants():
    # mode, ridge, update weight, change the calibration threshold
    return {
        "anchor": ("direct", 0.04, 0.0, True),
        "positive": ("positive", 0.035, 1.0, True),
        "signed": ("direct", 0.035, 1.0, True),
        "fresh": ("orthogonal", 0.04, 1.0, True),
        "mild": ("orthogonal", 0.04, 0.4, True),
        "same_cut": ("orthogonal", 0.04, 0.4, False),
        "robust": ("robust", 0.08, 0.55, True),
    }


def encoding(base, inputs, tr, rule):
    v = inputs
    if rule in ("orthogonal", "robust"):
        b = np.column_stack([np.ones(len(base)), base])
        x = b[tr]
        # Project only on training folds. The tiny ridge keeps duplicates stable.
        beta = np.linalg.solve(x.T @ x + 0.02 * np.eye(x.shape[1]), x.T @ inputs[tr])
        v = inputs - b @ beta
    h = v[tr]
    mu = h.mean(0)
    sd = h.std(0).clip(0.35)
    return ((v - mu) / sd).clip(-4, 4)


def correction(z, base, x, use, y, spec):
    rule, ridge, weight, _ = spec
    if not weight:
        return np.zeros(len(z)), np.zeros(x.shape[1])
    u = encoding(base, x, use, rule)
    if rule == "robust":
        u = u * (0.2 + 0.8 / np.cosh(0.45 * z))[:, None]
    f = u[use]
    q = z[use]
    t = y[use]

    def fun(coef):
        v = q + f @ coef
        return (np.logaddexp(v, 0.0) - v * t).mean() + ridge * (coef @ coef), f.T @ (
            expit(v) - t
        ) / len(q) + 2.0 * ridge * coef

    bounds = [(0.0 if rule == "positive" else -2.5, 2.5)] * x.shape[1]
    opt = minimize(
        fun,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-11, "maxiter": 200},
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(opt.message)
    return (weight * (u @ opt.x)).clip(-1.7, 1.7), opt.x


def extension(p, keys, d, aux):
    voice = p == "valid"
    main = collect(p, keys)
    if voice:
        return main, d.time[:, :-1], d.time
    both = np.row_stack([main, collect("weak", keys)])
    return both, np.row_stack([d.time, aux.time]), None


def evaluate(p):
    voice = p == "valid"
    d = cues(p)
    aux = None if voice else cues("weak")
    cy = truth(p, "dog")
    wy = None if voice else truth("weak", "dog")
    y = truth(p)
    good = usable(p)[d.g]
    ref = reference(p)
    records = []
    for i, j, tr, held, w, wh, risk, a, b in folds(p, d, aux):
        ca, cb = scene(p, "anchor", cy, wy, tr, w, risk, d, aux)
        records.append((i, j, tr, held, w, wh, a, b, ca, cb))
    stats = {}
    store = {}
    for group, keys in panels(voice).items():
        x, first, second = extension(p, keys, d, aux)
        for name, spec in variants().items():
            label = group + "_" + name
            pred = np.full((3 if voice else 1, len(y)), np.nan)
            other = np.full((3, len(y)) if voice else (len(aux.g),), np.nan)
            shifts = []
            coefs = []
            cuts = []
            for i, j, tr, held, w, wh, a, b, ca, cb in records:
                use = (tr & cy)[d.g]
                trwin = tr[d.g]
                te = held[d.g]
                if voice:
                    for z, base, out in [(a, first, pred), (b, second, other)]:
                        offset, coef = correction(z, base, x, use, y, spec)
                        q = adjust(z + offset, ca, True)
                        fit = q if spec[-1] else adjust(z, ca, True)
                        cut = threshold(fit[trwin], y[trwin])[0]
                        out[i, te] = q[te] - cut
                        shifts.append(np.abs(offset[te]))
                        coefs.append(coef)
                        cuts.append(cut)
                else:
                    both = np.r_[a, b]
                    valid = np.r_[use, np.zeros(len(b), bool)]
                    target = np.r_[y, np.zeros(len(b), bool)]
                    offset, coef = correction(both, first, x, valid, target, spec)
                    delta, dw = np.split(offset, [len(a)])
                    q = adjust(a + delta, ca, False)
                    u = adjust(b + dw, cb, False)
                    m, r = (
                        (q, u)
                        if spec[-1]
                        else (adjust(a, ca, False), adjust(b, cb, False))
                    )
                    cut = homecut(
                        m[trwin],
                        y[trwin],
                        np.maximum.reduceat(r, aux.st)[w],
                        wy[w],
                        r[(w & ~wy)[aux.g]],
                    )
                    pred[0, te] = q[te] - cut
                    other[wh[aux.g]] = u[wh[aux.g]] - cut
                    shifts.append(abs(delta[te]))
                    coefs.append(coef)
                    cuts.append(cut)
            z = pred.mean(0)
            if voice:
                z = styles(z, other.mean(0), d.g, d.st)["confirmed"]
            if not np.array_equal(np.isfinite(z), good):
                raise ValueError("mask")
            if name == "anchor" and not np.allclose(z, ref, equal_nan=True, atol=1e-6):
                raise ValueError("no-op")
            qty = report(y[good], z[good] >= 0)
            row = {
                "total": qty,
                "columns": keys,
                "recipe": spec,
                "mean_signed_weight": np.mean(coefs, 0).tolist(),
                "mean_absolute_weight": np.abs(coefs).mean(0).tolist(),
                "mean_shift": float(np.concatenate(shifts).mean()),
                "thresholds": [float(k) for k in cuts],
            }
            store[label] = z
            if not voice:
                weak = np.maximum.reduceat(other, aux.st)
                wk = usable("weak")
                if not np.array_equal(wk, np.isfinite(weak)):
                    raise ValueError("weak mask")
                row["weak"] = report(wy[wk], weak[wk] >= 0)
                row["negative_windows"] = int(((other >= 0) & (wk & ~wy)[aux.g]).sum())
                store["weak_" + label] = weak
            stats[label] = row
            print(
                p,
                label,
                qty["tp"],
                qty["fp"],
                qty["fn"],
                row.get("negative_windows", ""),
                round(row["mean_shift"], 4),
                flush=True,
            )
    save(stats, RES / (p + "_adjust41.json"))
    np.savez(MODELS / (p + "_adjust41.npz"), **store)


def verify():
    obj = Record(ROOT)
    pairs = []
    for p in ("valid", "cal"):
        key = p + "_adjust41"
        stats = json.loads((RES / (key + ".json")).read_text())
        with np.load(MODELS / (key + ".npz")) as res:
            for label in stats:
                obj.put(p, label, res[label], [key, label, "total"])
                if p == "cal":
                    obj.put("weak", label, res["weak_" + label], [key, label, "weak"])
        for tag in (
            "guard_positive",
            "guard_signed",
            "context_signed",
            "all_signed",
            "tracks_fresh",
            "context_mild",
            "all_mild",
            "all_robust",
        ):
            pairs.append((p, "guard_anchor", tag))
    obj.finish()
    run(ROOT, pairs, "intervals41")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("parts", nargs="+", choices=["valid", "cal", "record"])
    for p in a.parse_args().parts:
        if p == "record":
            verify()
        else:
            evaluate(p)
