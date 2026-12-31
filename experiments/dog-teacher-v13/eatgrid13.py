"""Separate evidence from the trained clip token and the exploratory patch projections."""

import argparse

import numpy as np
from cache11 import CACHE, index
from eat13 import COLUMNS
from halfgrid import pooling
from scene11 import summarize
from tables11 import clip_features, context_features, dense_features, layout


def grid(p):
    base = CACHE / p
    if (base / "eat13_local.npy").exists():
        return
    meta = index(p)
    files, blocks = meta["files"], meta["chunks"]
    a = np.load(base / "eat13.npy")
    n = files[-1][3]
    assert a.shape == (len(blocks), 1551)
    b = np.memmap(
        base / "eat13.bin", mode="r", dtype="f2", shape=(n, len(COLUMNS))
    ).astype("f")
    d = np.asarray(blocks)[:, :2]
    starts = np.array([v[2] for v in files])
    offsets = np.searchsorted(d[:, 0], starts)
    assert np.array_equal(d[offsets, 0], starts)
    count = (d[:, 1] - d[:, 0]).astype("f")[:, None]
    mean = np.add.reduceat(a * count, offsets, axis=0) / np.add.reduceat(
        count, offsets, axis=0
    )
    peak = np.maximum.reduceat(a[:, 1024:], offsets, axis=0)
    v = np.column_stack([mean[:, 1024:], peak[:, COLUMNS]])
    np.save(base / "eat13_scene.npy", v)
    np.save(base / "eat13_cls.npy", mean[:, :1024])
    g, left, end = layout(files)
    t = np.minimum(left + 12, end - 1)
    block = np.searchsorted(d[:, 1], t, side="right")
    assert ((d[block, 0] <= t) & (d[block, 1] > t)).all()
    original = a[block, 1024:][:, COLUMNS]
    window = dense_features(b[:, :26], files)
    top = window[:, [0, 2, 3, 4, 5, 7, 8, 9, 11, 16]]
    z = np.column_stack(
        [
            original,
            window,
            window[:, :16] - original[:, :16],
            clip_features(top, g),
            context_features(top, g),
        ]
    )
    hh = pooling(files, b[:, :26])
    np.save(base / "eat13_half.npy", hh.astype("f"))
    np.save(
        base / "eat13_combo.npy", np.column_stack([v, summarize(window[:, :52], g)])
    )
    if not np.isfinite(z).all():
        raise ValueError("nonfinite")
    np.save(base / "eat13_local.npy", z.astype("f"))


def diagnostic(p):
    from fit12 import lab, load

    tag = load(p, "eat13_scene")
    yy = lab(p, "dog")
    for k, pred in [
        ("Dog", tag[:, 74]),
        ("canine", tag[:, 74:81].max(1)),
        ("vs feline", tag[:, 74] - 0.23 * tag[:, 81]),
    ]:
        print(p, k, summarize_score(yy, pred), flush=True)
    if p not in ("weak",):
        t = load(p, "eat13_local")
        print(
            p,
            "patch",
            summarize_score(lab(p, "broad"), t[:, len(COLUMNS) + 2]),
            flush=True,
        )


def summarize_score(y, z):
    from learning import report, threshold
    from sklearn.metrics import average_precision_score

    cut = threshold(z, y)
    if isinstance(cut, tuple):
        cut = cut[0]
    return [
        round(float(average_precision_score(y, z)), 5),
        *np.round(np.percentile(z, [1, 50, 99]), 2),
        report(y, z >= cut)["f1"],
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    for p in a.parts:
        grid(p)
        if p in ("cal", "valid", "weak"):
            diagnostic(p)
