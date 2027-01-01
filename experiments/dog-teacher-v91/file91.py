"""Independent recognition of canine sounds with hard negatives from FSD50K training."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit90 import PART
from cache11 import CACHE
from choose90 import digest
from fit12 import boundaries, feature
from fsd90 import LOCAL
from fsd90 import RES as R90
from learning import report, save
from lock72 import TAG
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
TMP = Path("local91")
DEV = ["cal", "valid", "weak", TAG]
KEYS = ["yam", "hidden", "ced", "eat", "aves", "wide"]


def ready():
    with np.load(LOCAL / "train90.npz") as f:
        keep = f["keep"]
        y = f["dog"]
        source = f["group"]
        cat = f["cat"]
    ref = json.loads((R90 / "audit90.json").read_text())
    if ref["digest"] != digest(keep.astype(int).tolist()) or not np.array_equal(
        y, cat == "dog"
    ):
        raise ValueError("eligibility")
    if len(boundaries(PART)[1]) != len(keep):
        raise ValueError("order")
    return keep, y[keep], source[keep], cat[keep]


def view(p, key):
    s = CACHE / p

    def read(name):
        raw = np.load(s / (name + ".npy"), mmap_mode="r")
        if not np.isfinite(raw).all():
            raise ValueError(name)
        return raw.astype("f")

    g, st = boundaries(p)
    if key == "ced" and not (s / "cedscene12.npy").is_file():
        feature(p, "cedscene12")
    if key in ("yam", "hidden"):
        a = np.log(0.001 + read("yam")) if key == "yam" else np.log1p(read("yam_emb"))
        n = np.bincount(g)[:, None]
        mean = np.add.reduceat(a, st, axis=0) / n
        peak = np.maximum.reduceat(a, st, axis=0)
        dev = (np.add.reduceat(a * a, st, axis=0) / n - mean * mean).clip(0) ** 0.5
        # All windows of one clip contribute to one training vector.
        x = np.column_stack((mean, peak, dev))
    else:
        x = read(
            {
                "ced": "cedscene12",
                "wide": "scene12",
                "eat": "eat13_scene",
                "aves": "aves13_scene",
            }[key]
        )
    if len(x) != len(st) or x.ndim != 2:
        raise ValueError("summary")
    return x.astype("f")


def transform(a, mean, scale):
    z = ((a - mean) / scale).clip(-5, 5)
    return (
        z / (np.linalg.norm(z, axis=1, keepdims=True) + 0.03 * z.shape[1] ** 0.5)
    ).astype("d")


def estimate(x, y, w):
    center = x.mean(0, dtype="d").astype("f")
    st = x.std(0)
    scale = st.clip(max(0.15 * np.median(st), 1e-4))
    z = transform(x, center, scale)
    gram = z @ z.T
    coef = []
    for c in (1.5, 7, 28):
        model = SVC(C=c, kernel="precomputed", tol=1.0e-5).fit(gram, y, sample_weight=w)
        v = (model.dual_coef_ @ z[model.support_])[0]
        b = model.intercept_[0]
        np.testing.assert_allclose(z @ v + b, model.decision_function(gram), atol=1e-7)
        coef.append(np.r_[v, b])
    a = np.mean(coef, 0)
    return dict(mean=center, scale=scale, coef=a[:-1], bias=a[-1])


def apply(x, c):
    return 3.0 * (transform(x, c["mean"], c["scale"]) @ c["coef"] + c["bias"])


def weight(y, group, style):
    w = 1.0 / np.bincount(group)[group] ** 0.45
    if style == "all":
        w *= np.where(y, 1.25, 1.0)
    if style == "cat":
        w *= np.where(y, 1.0, 1.45)
    return (w / w.mean()).astype("d")


def fit_one(key):
    keep, y, group, cat = ready()
    a = view(PART, key)[keep]
    fmeta = {}
    for target, u in [("all", np.ones(len(y), bool)), ("cat", y | (cat == "cat"))]:
        t = y[u]
        g = group[u]
        x = a[u]
        fold = StratifiedGroupKFold(5, shuffle=True, random_state=9107)
        oof = np.full(len(t), np.nan)
        marker = np.zeros(len(t), int)
        for train, test in fold.split(x, t, g):
            if set(g[train]) & set(g[test]):
                raise ValueError("source")
            c = estimate(x[train], t[train], weight(t[train], g[train], target))
            oof[test] = apply(x[test], c)
            marker[test] += 1
        if not np.isfinite(oof).all() or not (marker == 1).all():
            raise ValueError("coverage")
        m = report(t, oof >= 0)
        fmeta[target] = dict(
            clips=len(t),
            uploaders=len(set(g)),
            metrics=m,
            ap=float(average_precision_score(t, oof)),
            auc=float(roc_auc_score(t, oof)),
        )
        print(
            key,
            target,
            m["tp"],
            m["fp"],
            m["fn"],
            round(fmeta[target]["ap"], 5),
            flush=True,
        )
        c = estimate(x, t, weight(t, g, target))
        np.savez(MODELS / (key + "_" + target + ".npz"), **c)
    save(fmeta, RES / (key + "91.json"))
    TMP.mkdir(exist_ok=True)
    for p in DEV:
        x = view(p, key)
        out = {}
        for k in ("all", "cat"):
            with np.load(MODELS / (key + "_" + k + ".npz")) as f:
                out[k] = apply(x, f)
        np.savez(TMP / (p + "_" + key + ".npz"), **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=KEYS)
    for key in ap.parse_args().keys:
        fit_one(key)
