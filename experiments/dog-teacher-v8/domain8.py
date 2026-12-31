"""Acoustic-only features. No filenames, time index, dataset or labels go to a model."""

import numpy as np
from scipy.special import expit
from branch import vicinity


def make_features(paths, atst, passt, mn10, mn40, yam):
    out = []

    def add(*columns):
        out.extend(columns)

    def temporal(a):
        t = vicinity(a, paths, 3)
        add(t[2], t[4], t[2:5].max(0), t.mean(0), np.sort(t, axis=0)[-2], t.max(0))

    def cols(a):
        out.extend(a.T)

    mean = (atst + passt) / 2
    mobile = 0.5 * (mn10 + mn40)
    assert mobile.shape == (len(paths), 3, 19)
    local, mid, clip = mobile.transpose((1, 0, 2))
    cols(atst)
    cols(passt)
    cols(mean)
    for z in [local, mid, clip, mn10[:, 0], mn40[:, 0]]:
        cols(z)
    idx = [67, 68, *range(69, 81), 36, 38, 40, 41, 0, 132]
    cols(yam[:, idx])
    call = mean[:, 1:7].max(1)
    canine = mean[:, :8].max(1)
    feline = mean[:, 10:12].max(1)
    cat = local[:, 9:14].max(1)
    ydog = yam[:, 69:76].max(1)
    ycat = yam[:, 76:81].max(1)
    add(
        call,
        canine,
        feline,
        canine - feline,
        canine - mean[:, 12],
        call - mean[:, 7],
        cat,
        ydog,
        ycat,
    )
    for a in (
        expit(call),
        expit(canine),
        expit(mean[:, 7]),
        expit(feline),
        local[:, 2],
        local[:, 3:7].max(1),
        local[:, 7],
        local[:, 16],
        cat,
        ydog,
        yam[:, 40],
        ycat,
    ):
        temporal(a)
    m = np.column_stack(out).astype("f")
    if not np.isfinite(m).all():
        raise ValueError("nonfinite features")
    return m


def from_cache(part):
    if part in ("room", "strong"):
        x = np.load(part + "_yam.npz")
        p = x["prob"]
    else:
        x = np.load(part + "_x.npz")
        p = x["p"]
    features = make_features(
        x["paths"],
        *[
            np.load(part + "_" + key + ".npy")
            for key in ("atst", "passt", "mn10", "mn40")
        ],
        p,
    )
    return x["paths"], features
