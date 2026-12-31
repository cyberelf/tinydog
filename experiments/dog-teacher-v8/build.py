"""Fit an independent linear probe using only the training partitions."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from prep import R, anno
from branch import features, rescue


def learn():
    E = []
    Y = []
    for part in ["strong", "room"]:
        db = np.load(part + "_yam.npz")
        ev = anno("train" if part == "strong" else part)
        names = db["paths"]
        times = (
            np.arange(len(names))
            - np.maximum.accumulate(
                np.where(np.r_[True, names[1:] != names[:-1]], np.arange(len(names)), 0)
            )
        ) * 0.5
        y = np.array(
            [
                any(t < b and t + 1 > a for a, b in ev[Path(n).name])
                for t, n in zip(times, names, strict=True)
            ]
        )
        print(part, len(y), y.sum())
        E.append(db["emb"])
        Y.append(y)
    x = np.concatenate(E).astype("d")
    model = LogisticRegression(max_iter=400, C=0.003).fit(x, np.concatenate(Y))
    np.save("probe.npy", np.r_[model.coef_.flatten(), model.intercept_])


def prepare(part):
    db = np.load(part + "_yam.npz")
    names = db["paths"]
    if part in ("valid", "cal"):
        o = np.load(R / "oof.npz")
        ix = o["house"] == (part == "cal")
        target = o["paths"][ix]
    else:
        o = np.load(R / (part + "_second.npz"))
        target = o["paths"]
    order = {k: j for j, k in enumerate(dict.fromkeys(target))}
    index = np.argsort([order[k] for k in names], kind="stable")
    assert np.array_equal(names[index], target)
    p = db["prob"][index]
    probe = np.load("probe.npy")
    h = db["emb"][index] @ probe[:-1] + probe[-1]
    a = {k: v.astype("d") for k, v in np.load(R / (part + "_evidence.npz")).items()}
    m, q = features(a, p, target, h)
    if part in ("valid", "cal"):
        assert np.allclose(m[:, 1], o["expanded"][ix], atol=1.0e-6)
        np.savez(part + "_dev.npz", y=o["y"][ix], fold=o["fold"][ix])
    else:
        assert np.allclose(q, o["temporal"], atol=1.0e-6)
        q = o["temporal"]
    np.savez(part + "_x.npz", x=m, q=q, p=p, paths=target, rescue=rescue(p, target))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    if "fit" in a.parts:
        learn()
    for part in a.parts:
        if part != "fit":
            prepare(part)
