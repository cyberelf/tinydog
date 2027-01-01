"""Measure weak and timed training separately with held-out, source-grouped cuts."""

from argparse import ArgumentParser

import numpy as np
from data86 import get
from eval91 import dev, score
from fit12 import boundaries
from inputs92 import RES, TMP
from learning import save
from lock72 import TAG
from rank28 import splits
from sklearn.metrics import average_precision_score
from train92 import RECIPES
from tune78 import cuts


def raw(q, k):
    g = boundaries(q.part)[0]
    with np.load(TMP / (q.part + "_" + k + ".npz")) as r:
        x = r["window"][q.mask[g]]
        s = r["scene"][q.mask]
    if x.shape != (len(q.file), 4) or s.shape != (len(q.label), 3):
        raise ValueError("layout")
    return x[:, 0], 0.65 * s[:, 0] + 0.35 * s[:, 1]


def folds(part, aux):
    if part == "valid":
        return [a for a, _ in splits(part)]
    return [aux[part]]


def calibrate(q, local, file, cv, base=None):
    out = np.full((len(cv), len(local)), np.nan)
    clip = np.full((len(cv), len(file)), np.nan)
    fitted = []
    for i, fold in enumerate(cv):
        for j in range(5):
            tr, te = fold != j, fold == j
            if base is None:
                cut = cuts(q.y[tr[q.file]], local[tr[q.file]])["balance"]
                ct = cuts(q.label[tr], file[tr])["balance"]
            else:
                cut, ct = base[5 * i + j]
            fitted.append([cut, ct])
            use = te[q.file]
            out[i, use] = local[use] - cut
            clip[i, te] = file[te] - ct
    if not np.isfinite(clip).all() or not np.isfinite(out).all():
        raise ValueError("coverage")
    return out.mean(0), clip.mean(0), fitted


def variants(z, g, x, t):
    a = x.clip(-6, 6)
    b = t[g].clip(-5, 5)
    v = 0.24 * a + 0.13 * b
    match = a * b > 0
    return dict(
        single=x,
        local=z + 0.25 * a,
        scene=z + 0.20 * b,
        combine=z + v,
        agree=z + np.where(match, v, 0),
        certain=z + np.where(match & (abs(a) > 1) & (abs(b) > 1), v, 0),
        suppress=z + np.minimum(v, 0),
        rescue=z + np.maximum(v, 0),
    )


def run(keys, title):
    other = {TAG if a.title == "history" else a.title: a.fold for a in get()}
    scores = {}
    selection = {}
    weak_ref = {}
    for q in dev():
        p = q.part
        cv = folds(p, other)
        rows = {"anchor": score(q, q.anchor)}
        vals = {k: raw(q, k) for k in keys}
        if len(keys) > 1:
            vals["mean"] = tuple(
                np.mean(v, 0) for v in zip(*vals.values(), strict=True)
            )
        summary = {}
        direct = {}
        for k, (x, s) in vals.items():
            a, b, params = calibrate(
                q, x, s, cv, weak_ref.get(k) if p == "weak" else None
            )
            if p == "cal":
                weak_ref[k] = params
            summary[k] = {
                "held_out": params,
                "clip_ap": float(average_precision_score(q.label, s)),
            }
            if q.y is not None:
                summary[k]["full"] = [
                    cuts(q.y, x)["balance"],
                    cuts(q.label, s)["balance"],
                ]
                summary[k]["window_ap"] = float(average_precision_score(q.y, x))
            direct[k + "_local"] = a
            direct[k + "_file"] = b
            for name, m in variants(q.anchor, q.file, a, b).items():
                rows[k + "_" + name] = score(q, m)
        scores[p] = rows
        selection[p] = summary
        np.savez(TMP / (p + "_" + title + "_calibrated.npz"), **direct)
        for k, v in rows.items():
            if k == "anchor" or k.endswith(("_combine", "_single")):
                m = v.get("windows", v["files"])
                print(p, k, m["tp"], m["fp"], m["fn"], v["empty_fp"], flush=True)
    save(scores, RES / (title + "_results92.json"))
    save(selection, RES / (title + "_cuts92.json"))


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+", choices=RECIPES)
    ap.add_argument("--group", choices=["control", "full"], required=True)
    a = ap.parse_args()
    run(a.names, a.group)
