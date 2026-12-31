"""Recording-level species discriminators on frozen embeddings, without test normalization."""

import argparse
import time

import numpy as np
from cache11 import CACHE, index
from fit12 import RES, M, boundaries, lab, load, read
from halfgrid import counts, make
from learning import display, save, stats
from scipy.special import expit
from sklearn.svm import LinearSVC


def pool(x, st, w):
    n = np.diff(np.r_[st, len(x)])[:, None]
    avg = np.add.reduceat(x, st, axis=0) / n
    std = np.sqrt(np.maximum(0, np.add.reduceat(x * x, st, axis=0) / n - avg**2))
    peak = np.maximum.reduceat(x, st, axis=0)
    a = (0.01 + w) ** 1.35
    att = np.add.reduceat(x * a[:, None], st, axis=0) / np.add.reduceat(a, st)[:, None]
    return np.column_stack([avg, std, peak, att]).astype("f")


def raw(p, kind):
    g, st = boundaries(p)
    fp = CACHE / p / (kind + "pooled12.npy")
    if fp.is_file():
        return np.load(fp)
    if kind == "yam":
        x = load(p, "yam_emb")
        h = load(p, "yam")
        w = h[:, 67:81].max(1)
    elif kind in ("atst", "passt"):
        n = counts(index(p)["files"])
        st = n.cumsum() - n
        make(p, "repr")
        src = load(p, "half_repr")
        x = src[:, :768] if kind == "atst" else src[:, 768:]
        z = load(p, "half_tag")
        w = expit((z[:, :12] + z[:, 20:32]).max(1) * 0.5)
    elif kind == "scores":
        a = load(p, "atst")
        b = load(p, "passt")
        t = load(p, "additional")[:, :40]
        h = load(p, "yam")[:, np.r_[0:22, 32:48, 66:138, 420:426]]
        x = np.column_stack(
            [
                a,
                b,
                t,
                h,
                load(p, "mn10").reshape(len(g), -1),
                load(p, "mn40").reshape(len(g), -1),
            ]
        )
        w = expit(((a + b) * 0.5)[:, :12].max(1))
    else:
        raise ValueError(kind)
    v = pool(x, st, w)
    assert len(v) == g[-1] + 1 and np.isfinite(v).all()
    np.save(fp, v)
    return v


def features(xs, mu, sdev):
    x = (xs - mu) / sdev
    x = np.clip(x, -6.0, 6.0)
    length = np.sqrt(np.einsum("ij,ij->i", x, x))
    return x / (length[:, None] + 0.05 * x.shape[1] ** 0.5)


def fit(pools, parts, key):
    if not set(parts) <= set(("room", "extra", "animal")):
        raise ValueError(parts)
    target = "cat" if "cats" in key else "dog"
    y = np.concatenate([lab(p, target) for p in parts])
    w = np.concatenate(
        [
            np.ones(len(lab(p, target))) * dict(room=1.0, extra=0.43, animal=0.6)[p]
            for p in parts
        ]
    )
    outputs = {}
    paths = []
    for s in pools:
        x = np.concatenate([raw(p, s) for p in parts])
        mu = x.mean(0)
        sd = np.maximum(x.std(0), 0.05 * np.median(x.std(0)) + 1.0e-5)
        xt = features(x, mu, sd)
        # Equal ensemble of regularization strengths. Store only primal coefficients.
        models = [
            LinearSVC(
                C=c,
                dual=True,
                class_weight="balanced",
                max_iter=2500,
                tol=0.0001,
                random_state=1251,
            ).fit(xt, y, sample_weight=w)
            for c in (2.0, 14.0)
        ]
        co = np.mean([m.coef_[0] for m in models], 0)
        b = np.mean([m.intercept_[0] for m in models])
        fn = f"{key}_{s}.npz"
        np.savez(M / fn, mean=mu, scale=sd, coef=co, bias=b)
        paths.append(fn)
        for dev in ("cal", "weak"):
            z = features(raw(dev, s), mu, sd) @ co + b
            outputs.setdefault(dev, []).append(z)
            display(key + " " + dev + " " + s, stats(z * 3, lab(dev, target)))
    scores = {}
    for p, lst in outputs.items():
        v = np.column_stack(lst)
        z = np.mean(v, axis=1) * 3
        scores[p] = stats(z, lab(p, target))
        display(key + " " + p, scores[p])
        np.save(CACHE / p / (key + ".npy"), z)
        np.save(CACHE / p / (key + "_heads.npy"), v)
    save(
        dict(
            cfg=dict(parts=parts, target=target, pools=pools),
            heads=paths,
            metrics=scores,
        ),
        RES / (key + ".json"),
    )


def predict(p, key):
    f = CACHE / p / (key + ".npy")
    if f.exists():
        return np.load(f)
    d = read(key)
    outputs = []
    for name, fn in zip(d["cfg"]["pools"], d["heads"], strict=True):
        with np.load(M / fn) as m:
            z = features(raw(p, name), m["mean"], m["scale"]) @ m["coef"] + m["bias"]
            outputs.append(z)
    result = np.mean(outputs, axis=0) * 3
    np.save(f, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", action="store_true")
    args = ap.parse_args()
    parts = ["room", "extra"] + (["animal"] if args.animals else [])
    pools = ["yam", "scores", "atst", "passt"]
    for p in parts + ["cal", "weak"]:
        for s in pools:
            raw(p, s)
        print("pooled", p, time.strftime("%T"), flush=True)
    for target in ("dogs", "cats"):
        fit(pools, parts, "lin12_" + target + ("_plus" if args.animals else ""))
