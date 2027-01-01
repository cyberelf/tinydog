"""File-only annotation test, with identical representation and grouped calibration."""

import numpy as np
from cache11 import CACHE
from clean14 import usable
from eval91 import dev, score
from file91 import apply, estimate
from fit12 import boundaries
from grade92 import folds
from labels96 import data
from learn13 import truth
from learning import report, save
from panel96 import LOCAL, RES, ROOT
from sklearn.metrics import average_precision_score
from tune78 import cuts

VIEWS = ["compact", "yam", "scene", "edge", "hidden"]
MODELS = ROOT / "models"


def selected():
    a = [
        (i, s in "bgw")
        for p, i, s, c in data()
        if p == "supplement" and c == 2 and s != "u"
    ]
    idx, y = map(np.array, zip(*a, strict=True))
    if (
        len(a) != 54
        or y.sum() != 43
        or not usable("supplement", strict=True)[idx].all()
    ):
        raise ValueError("unknown set")
    return idx, y


def view(p, k, idx=None):
    g, st = boundaries(p)
    if idx is None:
        idx = np.arange(len(st))

    def read(name):
        return np.load(CACHE / p / (name + ".npy"), mmap_mode="r")

    if k == "hidden":
        n = np.bincount(g) + 1
        st = st + np.arange(len(st))
        x = read("half_repr")
        if n.sum() != len(x):
            raise ValueError("half")
    else:
        n = np.bincount(g)
        if k == "yam":
            x = np.log1p(read("yam_emb").astype("f"))
        elif k == "compact":
            x = np.column_stack([read("compact"), read("semantic12")])
        elif k == "scene":
            x = np.column_stack([read("basic"), read("additional")])
        elif k == "edge":
            x = read("skill12")
        else:
            raise ValueError("view")
    rows = []
    for i in idx:
        h = x[st[i] : st[i] + n[i]].astype("f")
        rows.append(np.r_[h.mean(0), h.std(0), h.max(0), h.min(0)])
    out = np.array(rows, "f")
    if not np.isfinite(out).all():
        raise ValueError("input")
    return out


def fit():
    MODELS.mkdir(exist_ok=True)
    idx, cy = selected()
    mask = usable("strong")
    uy = truth("strong", "dog")[mask]
    z = {}
    for k in VIEWS:
        q = view("valid", k)
        a = view("strong", k, np.flatnonzero(mask))
        c = view("supplement", k, idx)
        for key, w in [("base", 0), ("add", 1), ("balanced", 2)]:
            x, y = a, uy
            weight = np.ones(len(y))
            if w:
                x = np.vstack([x, c])
                y = np.r_[y, cy]
                # Keep file-level targets. The balanced arm compensates for
                # positive enrichment in the deliberately difficult sample.
                weight = np.r_[
                    weight,
                    np.ones(len(cy))
                    if w == 1
                    else 0.5 * len(cy) / np.where(cy, cy.sum(), (~cy).sum()),
                ]
            model = estimate(x, y, weight)
            np.savez(MODELS / f"{key}_{k}.npz", **model)
            z[f"{key}_{k}"] = apply(q, model)
            print(key, k, len(y), x.shape[1], flush=True)
    np.savez(LOCAL / "valid.npz", **z)


def center(a, cv, y):
    values = []
    for fold in cv:
        z = np.full(len(a), np.nan)
        for j in range(5):
            tr, te = fold != j, fold == j
            z[te] = a[te] - cuts(y[tr], a[tr])["balance"]
        if not np.isfinite(z).all():
            raise ValueError("fold")
        values.append(z)
    return np.mean(values, 0)


def grade():
    q = next(dev())
    if q.part != "valid":
        raise ValueError("dev")
    cv = folds("valid", None)
    m = {"anchor": score(q, q.anchor)}
    files = {}
    with np.load(LOCAL / "valid.npz") as f:
        all_scores = dict(f)
    for family in ("base", "add", "balanced"):
        a = np.stack([all_scores[f"{family}_{k}"] for k in VIEWS])
        all_scores[f"{family}_average"] = a.mean(0)
    for k, z in all_scores.items():
        pred = center(z, cv, q.label)
        files[k] = dict(
            ap=float(average_precision_score(q.label, z)),
            metrics=report(q.label, pred >= 0),
            full_cut=cuts(q.label, z)["balance"],
        )
        base = all_scores["base_" + k.split("_")[1]]
        delta = z - base
        shift = center(z, cv, q.label) - center(base, cv, q.label)
        high = np.maximum.reduceat(
            q.anchor, np.bincount(q.file).cumsum() - np.bincount(q.file)
        )
        for mode, t in dict(
            soft=0.18 * pred.clip(-5, 5),
            file=0.33 * pred.clip(-5, 5) * (high < 0.85),
            delta=0.4 * delta,
            centered=0.4 * shift,
        ).items():
            r = score(q, q.anchor + t[q.file])
            m[k + "_" + mode] = r
            if k.endswith("_average"):
                v = r["windows"]
                print(k, mode, v["tp"], v["fp"], v["fn"], r["empty_fp"], flush=True)
    save(dict(files=files, rules=m), RES / "effect96.json")


if __name__ == "__main__":
    fit()
    grade()
