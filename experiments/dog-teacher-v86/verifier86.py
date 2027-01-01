"""Calibrate a separate file verifier. No base decisions or metadata enter training."""

import time

import numpy as np
from catboost import CatBoostClassifier
from data86 import MODELS, RES, STORE, get
from learning import save
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import SVC

SETS = ("tags", "other", "embedding")


def units(x, mu, scale):
    a = ((x - mu) / scale).clip(-8, 8)
    return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-5)


def stats(x):
    m = x.mean(0, dtype="d").astype("f")
    d = x.std(0)
    d = d.clip(max(1e-4, 0.16 * np.median(d)))
    return m, d


def kernel_fit(x, y):
    pars = {}
    large = []
    for k in SETS:
        a = x[k]
        sz = dict(
            tags=(1940, 885, 587, 684),
            other=(521,) * 3 + (40,) * 3,
            embedding=(1024,) * 3,
        )[k]
        if sum(sz) != a.shape[1]:
            raise ValueError("size")
        out = []
        for j, col in enumerate(np.split(a, np.cumsum(sz)[:-1], axis=1)):
            m, d = stats(col)
            pars[f"{k}_{j}_mu"] = m
            pars[f"{k}_{j}_scale"] = d
            out.append(units(col, m, d))
        z = (np.column_stack(out) / len(sz) ** 0.5).astype("d")
        large.append(z)
        pars[k + "_split"] = np.cumsum(sz)[:-1]
        gram0 = z @ z.T
        coef = []
        for c in (2.0, 12.0):
            svm = SVC(C=c, kernel="precomputed", tol=1.0e-5).fit(gram0, y)
            coef.append(np.r_[(svm.dual_coef_ @ z[svm.support_])[0], svm.intercept_[0]])
        pars[k + "_linear"] = np.mean(coef, 0)
    # A kernel on equally weighted views. Use it as an exploratory comparison only.
    gram = np.mean([a @ a.T for a in large], 0)
    curved = 0.45 * gram + 0.55 * np.exp(1.8 * (gram - 1))
    model = SVC(C=8, kernel="precomputed").fit(curved, y)
    # Intermediate supports remain private and are not needed by the deployed linear head.
    idx = model.support_
    pars["intercept"] = model.intercept_[0]
    pars["coef"] = model.dual_coef_[0]
    for k, a in zip(SETS, large, strict=True):
        pars[k + "_supports"] = a[idx].astype("f")
    return pars


def predict(x, params):
    v = {}
    grams = []
    for k in SETS:
        a = np.split(x[k], params[k + "_split"], axis=1)
        z = (
            np.column_stack(
                [
                    units(b, params[f"{k}_{j}_mu"], params[f"{k}_{j}_scale"])
                    for j, b in enumerate(a)
                ]
            )
            / len(a) ** 0.5
        )
        w = params[k + "_linear"]
        v[k] = 3.2 * (z @ w[:-1] + w[-1])
        if "coef" in params:
            grams.append(z @ params[k + "_supports"].T)
    v["linear"] = np.mean(list(v.values()), axis=0)
    if grams:
        g = np.mean(grams, axis=0, dtype="d")
        v["curve"] = 3.2 * (
            (0.45 * g + 0.55 * np.exp(1.8 * (g - 1))) @ params["coef"]
            + params["intercept"]
        )
    d = params["short_scale"]
    y = (x["short"] - params["short_mean"]) / d
    v["short"] = y @ params["short_coef"] + params["short_bias"]
    return v


def fit(x, y, te, final):
    p = kernel_fit(x, y)
    mean, dev = stats(x["short"])
    lr = LogisticRegression(C=0.42, solver="lbfgs", max_iter=500, tol=1e-7).fit(
        (x["short"] - mean) / dev, y
    )
    p.update(
        short_mean=mean,
        short_scale=dev,
        short_bias=lr.intercept_[0],
        short_coef=lr.coef_[0],
    )
    a = predict(te, p)
    scores = []
    for j in (8601, 8603, 8607):
        tree = CatBoostClassifier(
            depth=4,
            iterations=145,
            learning_rate=0.075,
            l2_leaf_reg=2.7,
            random_seed=j,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        tree.fit(x["short"], y)
        scores.append(
            tree.predict(te["short"], prediction_type="RawFormulaVal", thread_count=1)
        )
        if final:
            tree.save_model(str(MODELS / f"short_{j}.cbm"))
    a["tree"] = np.mean(scores, 0)
    a["balanced"] = (a["linear"] + a["short"] + a["tree"]) / 3.0
    a["strict"] = np.maximum(a["linear"], a["short"])
    if final:
        pars = {
            k: v
            for k, v in p.items()
            if not k.endswith("_supports") and k not in ["coef", "intercept"]
        }
        np.savez(MODELS / "verifier.npz", **pars)
        with np.load(MODELS / "verifier.npz") as pp:
            b = predict(te, pp)
            for name, score in b.items():
                np.testing.assert_allclose(a[name], score, atol=1.0e-7)
    return a


def build():
    parts = get()
    y = np.concatenate([q.label for q in parts])
    fold = np.concatenate([q.fold for q in parts])
    with np.load(STORE / "features.npz") as f:
        x = dict(f)

    def cut(i):
        return {k: w[i] for k, w in x.items()}

    z = {}
    for j in range(5):
        tr = fold != j
        p = fit(cut(tr), y[tr], cut(~tr), False)
        for k, a in p.items():
            z.setdefault(k, np.full(len(y), np.nan))[~tr] = a
        print("fold", j, time.strftime("%T"), flush=True)
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("invalid")
    np.savez(STORE / "verify.npz", **z)
    out = {}
    for k, a in z.items():
        out[k] = {
            "auc": float(roc_auc_score(y, a)),
            "ap": float(average_precision_score(y, a)),
            "fn": int((y & (a < 0)).sum()),
            "fp": int((~y & (a >= 0)).sum()),
        }
        print(k, out[k], flush=True)
    save(out, RES / "files86.json")
    fit(x, y, cut(np.arange(20)), True)


if __name__ == "__main__":
    build()
