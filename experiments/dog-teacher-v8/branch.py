"""Domain-independent acoustic scores plus a separate household panting rule."""

import numpy as np


def move(x, path, k, default):
    i = np.arange(len(x)) + k
    j = i.clip(0, len(x) - 1)
    return np.where((i == j) & (path == path[j]), x[j], default)


def vicinity(x, path, r, default=0):
    return np.stack([move(x, path, i, default) for i in range(-r, r + 1)])


def signals(p, paths):
    dog = p[:, 69:76].max(1)
    bark = p[:, 70:74].max(1)
    cat = p[:, 76:81].max(1)
    pant = p[:, 40]
    anc = vicinity(dog, paths, 4)
    breaths = vicinity(pant, paths, 3)
    support = np.sort(anc, axis=0)[-2]
    cluster = np.sort(breaths, axis=0)[-2]
    return dog, bark, cat, pant, support, cluster


def rescue(p, paths):
    """Household-only override. Require two nearby observations, or strong local evidence."""
    dog, bark, cat, pant, support, cluster = signals(p, paths)
    animal = p[:, 67:69].max(1)
    feline = vicinity(cat, paths, 2).max(0)
    breath = vicinity(pant, paths, 1).max(0)
    local = vicinity(dog, paths, 1).max(0)
    # Protect against human breathing, cats and isolated clicks.
    panting = np.maximum(np.minimum(pant, cluster * 2), np.minimum(pant, local * 2))
    follow = np.minimum.reduce([breath, cluster * 2, local * 2, animal * 2])
    barks = np.minimum.reduce([dog, bark * 1.2, support * 1.5])
    # For a long breath, require multi-window support and a nearby dog cue.
    series = np.minimum.reduce([cluster, local, breath * 3])
    breath_score = np.maximum.reduce([panting, follow, series])
    rough = np.minimum.reduce([dog, support, np.maximum(p[:, 74:76].max(1), p[:, 36])])
    return np.column_stack([breath_score, barks, rough]) * (1 - feline[:, None])


def features(a, p, n, h):
    from context import cues, apply

    x = cues(a, n)
    q = apply(x, [0.1, 0, 0.32, 0])
    dog, bark, cat, pant, support, cluster = signals(p, n)
    s1 = vicinity(q, n, 1, -2.5)
    s2 = vicinity(q, n, 4, -2.5)
    spec = np.stack([a["spec_" + k + "dogPeak"] for k in ("atst", "passt", "beats")])
    fel = np.stack([a["spec_" + k + "catPeak"] for k in ("atst", "passt", "beats")])
    c = vicinity(cat, n, 2)
    prob = [
        dog,
        bark,
        cat,
        pant,
        support,
        cluster,
        p[:, 0],
        p[:, 36],
        p[:, 67],
        p[:, 68],
        p[:, 74],
        p[:, 75],
        p[:, 132],
    ]
    m = np.column_stack(
        [
            q,
            x[0],
            *x[1],
            *s1[[0, 2]],
            s1.min(0),
            s1.max(0),
            s2.max(0),
            s2.mean(0),
            s2.std(0),
            np.sort(s2, axis=0)[-3],
            h,
            *[
                a[k]
                for k in (
                    "v4",
                    "v5",
                    "v4gain",
                    "v5gain",
                    "tree",
                    "tree_special",
                    "atst_general166",
                    "passt_general166",
                    "atst_special166",
                    "spec_avg",
                    "spec_std",
                    "atstdogPeak",
                    "passtdogPeak",
                    "atstcatPeak",
                    "passtcatPeak",
                )
            ],
            spec.min(0),
            spec.max(0),
            fel.mean(0),
            spec.mean(0) - fel.mean(0),
            c.max(0),
            *prob,
            *[np.log(v + 0.005) for v in prob],
            vicinity(h, n, 2, -6).max(0),
            vicinity(h, n, 2, -6).mean(0),
        ]
    )
    assert np.isfinite(m).all()
    return m, q


def cat_guard(p, paths):
    """Two local cat calls plus weak local dog support, never a filename prior."""
    dog, _, cat, _, _, _ = signals(p, paths)
    return np.sort(vicinity(cat, paths, 3), axis=0)[-2] * (
        1 - vicinity(dog, paths, 1).max(0)
    )
