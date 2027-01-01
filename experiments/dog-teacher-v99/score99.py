"""Group-held-out evaluation of presence and conditional acoustic localization."""

from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np
from data86 import get
from eval91 import score
from evidence99 import MODELS, RES, TMP, layout
from fit12 import boundaries
from learning import save
from lock72 import TAG
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

KEYS = ("near", "sequence", "acoustic", "all")
C = (0.002, 0.025, 0.3)


@dataclass
class Block:
    items: list
    x: dict
    spans: dict
    g: np.ndarray
    label: np.ndarray
    y: np.ndarray
    fold: np.ndarray
    domain: np.ndarray


def build():
    items = get()
    views = {}
    spans = {}
    gs, labels, ys, folds, dom = [], [], [], [], []
    nf = nt = 0
    for q in items:
        p = TAG if q.title == "history" else q.title
        raw = boundaries(p)[0]
        keep = q.mask[raw]
        if not np.array_equal(np.unique(raw[keep], return_inverse=True)[1], q.file):
            raise ValueError("window order")
        with np.load(TMP / (p + ".npz")) as f:
            for key in [*KEYS, "scene"]:
                x = f[key][q.mask if key == "scene" else keep]
                if not np.isfinite(x).all():
                    raise ValueError("bad matrix")
                views.setdefault(key, []).append(x)
        gs.append(nf + q.file)
        labels.append(q.label.astype(bool))
        ys.append(
            q.y.astype("i") if q.y is not None else np.full(len(q.file), -1, dtype="i")
        )
        folds.append(q.fold)
        dom.append(np.repeat(q.title, len(q.label)))
        nf += len(q.label)
        spans[q.title] = slice(nt, nt + len(q.file))
        nt += len(q.file)
    x = {k: np.concatenate(v).astype("d") for k, v in views.items()}
    g, label, y, fold, domain = map(np.concatenate, [gs, labels, ys, folds, dom])
    n, _ = layout(g)
    if len(n) != len(label) or not (
        np.all((domain[g] == "weak") == (y < 0)) and np.all((y != 1) | label[g])
    ):
        raise ValueError("coverage")
    return Block(items, x, spans, g, label, y, fold, domain)


def fit(x, y, train, c, export=None):
    a = x[train]
    mu = a.mean(0)
    sigma = a.std(0).clip(1e-4)
    model = LogisticRegression(C=c, solver="lbfgs", tol=1e-7, max_iter=800)
    model.fit((a - mu) / sigma, y[train].astype("i"))
    if model.n_iter_[0] >= 800:
        raise ValueError("convergence")
    w = model.coef_[0] / sigma
    b = model.intercept_[0] - mu @ w
    if export is not None:
        np.savez(MODELS / (export + ".npz"), w=w, b=b)
    z = x @ w + b
    if not np.isfinite(z).all():
        raise ValueError("logits")
    return z


def joint(p, t):
    # logit(sigmoid(p) * sigmoid(t)) without saturation.
    return -np.logaddexp(np.logaddexp(-p, -t), -p - t)


def candidates(base, scene, direct, t):
    cond = joint(scene, t)
    only_if_seen = np.where(scene > 1.5, t, direct)
    shift = 0.25 * (cond - direct).clip(-3, 3)
    s = scene.clip(-6, 6)
    offset = 0.12 * expit(-abs(base))
    return dict(
        single=direct,
        conditional=cond,
        local=only_if_seen,
        direct_light=base + 0.19 * direct.clip(-5, 5),
        joint_light=base + 0.19 * cond.clip(-5, 5),
        joint_equal=base * 0.5 + cond * 0.5,
        residual=base + shift,
        uncertain=base + shift * expit(1.5 - abs(base)),
        selective=base + 0.21 * np.where((s > 1.5) | (s < -1.5), cond.clip(-6, 6), 0),
        weak=base + offset * np.minimum(0, s),
        strong=base + offset * np.maximum(0, s),
    )


def params(block, domain, c):
    d = block
    pref = domain + "_" + str(c).replace(".", "p")
    keep = (
        np.ones(len(d.label), bool)
        if domain == "pooled"
        else d.domain != ("cal" if domain == "history" else "history")
    )
    out = {k: np.full((2, len(d.y)), np.nan) for k in KEYS}
    scene = np.full(len(d.label), np.nan)
    for j in [0, 1, 2, 3, 4, None]:
        test = d.fold == j if j is not None else np.zeros(len(d.fold), bool)
        training = ~test & keep
        trained = training[d.g] & (d.y >= 0)
        if (d.fold[training] == j).any() or (d.y[trained] < 0).any():
            raise ValueError("split")

        def fit1(x, y, mask, key):
            return fit(x, y, mask, c, None if j is not None else pref + "_" + key)

        scene[test] = fit1(d.x["scene"], d.label, training, "scene")[test]
        for key in KEYS:
            for i, mask in enumerate([trained, trained & d.label[d.g]]):
                z = fit1(d.x[key], d.y, mask, key + "_" + str(i))
                out[key][i, test[d.g]] = z[test[d.g]]
    if not np.isfinite(scene).all() or not np.isfinite(list(out.values())).all():
        raise ValueError("incomplete")
    return pref, scene, out


def run(domains):
    d = build()
    MODELS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    metrics = {q.title: {"anchor": score(q, q.base)} for q in d.items}
    ap = {q.title: {} for q in d.items}
    for domain in domains:
        for c in C:
            pref, scene, out = params(d, domain, c)
            np.savez(TMP / (pref + ".npz"), scene=scene, **out)
            for q in d.items:
                name = q.title
                sl = d.spans[name]
                sc = scene[d.g[sl]]
                m = metrics[name]
                details = ap[name]
                details[pref] = dict(
                    scene=float(
                        average_precision_score(q.label, scene[d.domain == name])
                    )
                )
                for key, (direct, t) in out.items():
                    z = candidates(q.base, sc, direct[sl], t[sl])
                    if q.y is not None:
                        for method in ("single", "conditional"):
                            details[pref][key + "_" + method] = float(
                                average_precision_score(q.y, z[method])
                            )
                    for k, x in z.items():
                        m[pref + "_" + key + "_" + k] = score(q, x)
                a = m[pref + "_sequence_conditional"]
                b = a.get("windows", a["files"])
                print(pref, name, b["tp"], b["fp"], b["fn"], a["empty_fp"], flush=True)
            save(metrics, RES / "metrics99.json")
            save(ap, RES / "ap99.json")


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("domains", nargs="+", choices=["pooled", "cal", "history"])
    with threadpool_limits(limits=1):
        run(a.parse_args().domains)
