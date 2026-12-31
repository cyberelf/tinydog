"""Speaker-blind acoustic similarities. Only training waveforms form reference vectors."""

from pathlib import Path
import argparse
import time
import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from cache11 import CACHE, index
from clean14 import usable
from fit12 import load
from halfgrid import counts, locations, pooling
from learn13 import truth
from learning import stats, display, save
from speech14 import tracks

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
VIEWS = (
    "tags",
    "eff",
    "encoder",
    "yam",
    "wav",
    "perch",
    "biology",
    "question",
    "content",
    "shape",
    "wide",
)


def scaled(x, mu, std):
    a = ((x - mu) / std).clip(-5.0, 5.0)
    return a / np.maximum(np.sqrt((a * a).sum(1, keepdims=True)), 1.0e-4)


def norm(x):
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").astype("f")
    return mu, np.maximum(sd, 0.055 * np.median(sd) + 1.0e-5)


def summary(x, h, p):
    first = h.cumsum() - h
    g, _ = locations(h)
    if len(g) != len(x):
        raise ValueError("recording mismatch")
    mean = np.add.reduceat(x, first, axis=0) / h[:, None]
    sd = np.sqrt(
        np.maximum(0, np.add.reduceat(x * x, first, axis=0) / h[:, None] - mean**2)
    )
    peak = np.maximum.reduceat(x, first, axis=0)
    salient = np.stack(
        [softmax(p[i : i + n]) @ x[i : i + n] for i, n in zip(first, h, strict=True)]
    )
    return np.column_stack([mean, sd, peak, salient]).astype("f")


def matrix(p, k):
    files = index(p)["files"]
    h = counts(files)
    t = load(p, "half_tag")
    d = load(p, "atst")[:, :8].max(1)
    # Use the maximum dog-related score of the two fixed acoustic encoders.
    sal = (t[:, :8] + t[:, 20:28]).max(1) * 0.72
    if k == "tags":
        x = load(p, "scene12")
    elif k == "biology":
        x = np.column_stack([load(p, "aves13_scene"), load(p, "eat13_scene")])
    elif k == "content":
        x = np.column_stack([load(p, "aves13_cls"), load(p, "eat13_cls")])
    elif k == "encoder":
        x = summary(load(p, "half_repr"), h, sal)
    elif k == "perch":
        x = summary(load(p, "perch15"), h, sal)
    elif k == "eff":
        x = summary(pooling(files, load(p, "eff18"), ("mean", "max", "std")), h, sal)
    elif k == "wide":
        x = summary(
            np.column_stack([t, load(p, "half_wide"), load(p, "half_yam")]), h, sal
        )
    elif k == "wav":
        x = summary(pooling(files, tracks(p), ("mean",), step=96), h, sal)
    elif k == "shape":
        x = summary(
            pooling(files, load(p, "views17")[:, 252:364], ("mean", "max")), h, sal
        )
    elif k == "yam":
        x = summary(load(p, "yam_emb"), h - 1, d)
    elif k == "question":
        x = summary(load(p, "hidden16")[:, 2], h, sal)
    else:
        raise ValueError(k)
    if len(x) != len(files) or not np.isfinite(x).all():
        raise ValueError(k)
    return x


def kernel(x, method):
    if method == "linear":
        return x
    if method == "poly":
        return x * (0.5 + 0.5 * x)
    if method == "gauss":
        return np.exp(2.35 * (x - 1.0))
    if method == "laplace":
        return np.exp(-1.3 * np.sqrt(np.maximum(0.0, 1.0 - x)))
    raise ValueError(method)


def fit(x, y, weight):
    g = (x @ x.T).astype("d").clip(-1.0, 1.0)
    np.fill_diagonal(g, 1.0)
    betas = []
    methods = []
    for kind, scales in (
        ("linear", (1.0, 6.0)),
        ("poly", (4.0,)),
        ("gauss", (4.0,)),
        ("laplace", (3.0,)),
    ):
        u = kernel(g, kind)
        for c in scales:
            sv = SVC(C=c, kernel="precomputed", tol=1.0e-5, cache_size=256)
            sv.fit(u, y, sample_weight=weight)
            v = np.zeros(len(y) + 1)
            v[0] = sv.intercept_[0]
            v[sv.support_ + 1] = sv.dual_coef_[0]
            assert np.allclose(sv.decision_function(u), u @ v[1:] + v[0], atol=1.0e-5)
            betas.append(v)
            methods.append(kind)
    return np.stack(betas), np.array(methods)


def apply(p, name, view, prepared=None):
    if prepared is None:
        with np.load(MODELS / (name + ".npz")) as data:
            prepared = dict(data)
    d = prepared
    x = scaled(matrix(p, view), d["mean"], d["scale"])
    g = (x @ d["vectors"].T).astype("d").clip(-1.0, 1.0)
    z = np.stack(
        [
            kernel(g, k) @ b[1:] + b[0]
            for b, k in zip(d["coef"], d["methods"], strict=True)
        ]
    )
    scores = (2.7 * z.mean(0)).astype("f")
    np.save(CACHE / p / (name + ".npy"), scores)
    return scores


def train(k):
    name = "v20_" + k
    target = RES / (name + ".json")
    if target.exists():
        return
    use = usable("strong")
    x = matrix("strong", k)[use]
    y = truth("strong", "dog")[use]
    mu, s = norm(x)
    v = scaled(x, mu, s)
    print(k, x.shape, time.strftime("%T"), flush=True)
    beta, methods = fit(v, y, np.ones(len(y)))
    d = dict(mean=mu, scale=s, vectors=v.astype("f"), coef=beta, methods=methods)
    np.savez(MODELS / (name + ".npz"), **d)
    z = apply("valid", name, k, d)
    q = stats(z, truth("valid", "dog"))
    display(name, q)
    save(dict(view=k, train_count=len(y), metrics=q), target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=VIEWS)
    for k in ap.parse_args().keys:
        train(k)
