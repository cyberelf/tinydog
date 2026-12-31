"""Acoustic evidence per window. All temporal computations reset at file boundaries."""

import sys

import numpy as np
from branch import vicinity
from cache11 import index
from domain8 import make_features
from frames import CACHE


def layout(files):
    n = np.array([max(1, 1 + (z[1] - 16000) // 8000) for z in files])
    groups = np.repeat(np.arange(len(n)), n)
    ix = np.arange(len(groups)) - np.repeat(n.cumsum() - n, n)
    a = np.array([r[2] for r in files])[groups]
    b = np.array([r[3] for r in files])[groups]
    first = (ix * 25) // 2 + a
    return groups, first, b


def dense_features(frame, files):
    groups, a, b = layout(files)
    indices = np.minimum(a[:, None] + np.arange(25), b[:, None] - 1)
    x = frame[indices]
    # 10th, middle, and outer frames complement a single short impulse.
    avg = x.mean(1)
    peak = x.max(1)
    core = x[:, 3:-3].max(1)
    edge = np.maximum(x[:, :3].max(1), x[:, -3:].max(1))
    return np.column_stack([peak, avg, core, edge, peak - avg, x.std(1)])


def context_features(local, groups):
    len(groups)
    z = []
    for a in local.T:
        prev = vicinity(a, groups, 4, -20.0)
        past = prev[:4].max(0)
        future = prev[5:].max(0)
        z.extend(
            [
                np.minimum(past, future),
                np.maximum(past, future),
                prev[3],
                prev[5],
                np.sort(prev, axis=0)[-3],
            ]
        )
    return np.column_stack(z)


def clip_features(local, groups):
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    n = np.diff(np.r_[starts, len(groups)])
    avg = np.add.reduceat(local, starts, axis=0) / n[:, None]
    pk = np.maximum.reduceat(local, starts, axis=0)
    lo = np.minimum.reduceat(local, starts, axis=0)
    std = np.sqrt(
        np.maximum(0, np.add.reduceat(local**2, starts, axis=0) / n[:, None] - avg**2)
    )
    return np.column_stack(
        [avg[groups], pk[groups], lo[groups], std[groups], pk[groups] - local]
    )


def compressed(tags):
    call = tags[:, :8]
    feline = tags[:, 10:12].max(1)
    bark = call[:, 1:4].max(1)
    rough = call[:, 4:7].max(1)
    dog = call.max(1)
    return np.column_stack(
        [dog, bark, rough, call[:, 7], feline, tags[:, 12], dog - feline]
    )


def cp_features(raw):
    dog = raw[:, ::3]
    cat = raw[:, 1::3]
    speech = raw[:, 2::3]
    return np.column_stack(
        [
            dog,
            cat,
            speech.mean(1),
            dog.mean(1),
            dog.min(1),
            dog.std(1),
            cat.mean(1),
            (dog - cat).mean(1),
        ]
    )


def main_table(files, atst, passt, mn10, mn40, yam, cp, energy):
    groups, _, _ = layout(files)
    mean = (atst + passt) / 2
    mobile = (mn10 + mn40) / 2
    main = make_features(groups, atst, passt, mn10, mn40, yam)
    gas = compressed(mean)
    loc = mobile[:, 0]
    cpz = dense_features(cp_features(cp), files)
    top = loc[:, 2:9].max(1)
    mbcat = loc[:, 9:14].max(1)
    ydog = yam[:, 69:76].max(1)
    ycat = yam[:, 76:81].max(1)
    ys = yam[:, [0, 36, 38, 40, 41, 67, 68, 69, 70, 74, 75, 76]]
    candidates = np.column_stack(
        [
            gas,
            top,
            mbcat,
            loc[:, 16],
            ydog,
            ycat,
            cpz[:, 7],
            cpz[:, 10],
            cpz[:, 11],
            cpz[:, 2],
        ]
    )
    z = np.column_stack(
        [
            main,
            cpz,
            context_features(candidates, groups),
            clip_features(np.column_stack([candidates, ys]), groups),
            dense_features(energy.reshape(-1, 4).mean(1, keepdims=True), files),
            (gas[:, 0] - gas[:, 4]),
            ydog - ycat,
            top - mbcat,
            gas[:, 6] * ydog,
        ]
    )
    assert np.isfinite(z).all()
    return z.astype("f")


def maps(part, names):
    base = CACHE / part
    files = index(part)["files"]
    n = files[-1][-1]
    return [
        np.memmap(base / (name + ".bin"), mode="r", dtype="f2").reshape(n, -1)
        for name in names
    ]


def basic(part):
    base = CACHE / part
    files = index(part)["files"]
    cp = np.column_stack(
        [v[:, :3] for v in maps(part, ["cp_atst", "cp_passt", "cp_beats"])]
    ).astype("f")
    energy = np.memmap(base / "energy.bin", mode="r", dtype="f").reshape(-1, 4)
    x = main_table(
        files,
        *[
            np.load(base / (k + ".npy"))
            for k in ("atst", "passt", "mn10", "mn40", "yam")
        ],
        cp,
        energy,
    )
    return x


def additional(files, tags):
    groups, _, _ = layout(files)
    dog = np.column_stack([compressed(v) for v in tags])
    agg = compressed(np.mean(tags, axis=0))
    border = dense_features(agg, files)
    q = dense_features(dog[:, ::7], files)
    return np.column_stack(
        [
            border,
            q,
            clip_features(border[:, :7], groups),
            context_features(border[:, :7], groups),
        ]
    ).astype("f")


def compact(part):
    files = index(part)["files"]
    x = additional(
        files, [v[:, 768:].astype("f") for v in maps(part, ["atst", "passt"])]
    )
    return x


if __name__ == "__main__":
    for part in sys.argv[1:]:
        for kind, fn in [("basic", basic), ("compact", compact)]:
            path = CACHE / part / (kind + ".npy")
            if not path.exists():
                a = fn(part)
                np.save(path, a)
                print(part, kind, a.shape, flush=True)
