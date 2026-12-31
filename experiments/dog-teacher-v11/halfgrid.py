"""Summaries on a shared 500 ms grid. No model sees IDs, sources or labels."""

import argparse
import json

import numpy as np
from cache11 import CACHE, index
from prepare11 import DEV
from scipy.special import logit
from tables11 import maps
from targets import wins


def counts(files):
    return np.array([max(2, n // 8000) for _, n, _, _ in files])


def locations(lengths):
    g = np.repeat(np.arange(len(lengths)), lengths)
    p = np.arange(len(g)) - np.repeat(lengths.cumsum() - lengths, lengths)
    return g, p


def halves(files):
    lengths = counts(files)
    g, p = locations(lengths)
    start, end = np.array([r[2:] for r in files]).T
    left = np.minimum(start[g] + p * 25 // 2, end[g] - 1)
    right = np.minimum(start[g] + (p + 1) * 25 // 2, end[g])
    assert ((right > left) & (right - left <= 13)).all()
    return left, right


def pooling(files, x, kinds=("mean", "max"), step=512):
    left, right = halves(files)
    z = []
    for i in range(0, len(left), step):
        a = left[i : i + step, None]
        b = right[i : i + step, None]
        t = a + np.arange(13)
        rows = x[np.minimum(t, b - 1)].astype("f")
        weights = ((t < b) / (b - a)).astype("f")
        mean = np.einsum("btj,bt->bj", rows, weights)

        def pool(name):
            if name == "mean":
                return mean
            if name == "max":
                return rows.max(1)
            if name == "std":
                return (
                    np.einsum("btj,bt->bj", (rows - mean[:, None]) ** 2, weights) ** 0.5
                )
            if name == "edges":
                return np.column_stack([rows[:, 0], rows[:, -1]])
            raise ValueError(name)

        z.append(np.column_stack([pool(k) for k in kinds]))
    return np.vstack(z)


def adjacent_windows(files, x):
    g, p = locations(counts(files))
    i = np.arange(len(g)) - g
    a = i - (p > 0)
    b = i - (p == counts(files)[g] - 1)
    assert b[-1] == len(x) - 1 and a[0] == 0
    return np.column_stack([x[a], x[b]])


def half_features(part, src):
    base = CACHE / part
    files = index(part)["files"]

    def streams(*keys):
        return maps(part, keys)

    if src == "repr":
        return np.column_stack(
            [pooling(files, v[:, :768], ("mean",)) for v in streams("atst", "passt")]
        )
    if src == "yam":
        v = np.load(base / "yam.npy")[
            :, [67, 68, *range(69, 81), 36, 38, 40, 41, 0, 132]
        ]
        both = adjacent_windows(files, logit(np.clip(v, 1.0e-6, 0.999999)))
        return np.column_stack([both, np.exp(np.minimum(both, 0))])
    if src == "tag":
        cp = np.column_stack(
            [v[:, :3] for v in streams("cp_atst", "cp_passt", "cp_beats")]
        ).astype("f")
        mob = np.column_stack(streams("mn10", "mn40")).astype("f")
        tag = np.column_stack([v[:, 768:] for v in streams("atst", "passt")]).astype(
            "f"
        )
        energy = np.fromfile(base / "energy.bin", dtype="f").reshape(-1, 4)
        pooled = pooling(files, np.column_stack([tag, cp, mob, energy]))

        def cue(v):
            return np.column_stack(
                [
                    v[:, :8].max(1),
                    v[:, 1:4].max(1),
                    v[:, 4:7].max(1),
                    v[:, 7],
                    v[:, 10:12].max(1),
                ]
            )

        cues = np.column_stack(
            [cue(tag[:, :20]), cue(tag[:, 20:]), cp[:, ::3], cp[:, 1::3].mean(1)]
        )
        extra = pooling(files, cues, ("std", "edges"))
        return np.column_stack([pooled, extra])
    if src == "wide":
        return np.column_stack(
            [pooling(files, v) for v in streams("m2d", "asit", "asbeats")]
        )
    if src == "canine":
        return pooling(files, streams("canine")[0], ("mean", "max", "std", "edges"))
    raise ValueError(src)


def make(part, src, force=False):
    path = CACHE / part / ("half_" + src + ".npy")
    if path.is_file() and not force:
        return
    v = half_features(part, src).astype("f2")
    assert len(v) == sum(counts(index(part)["files"])) and np.isfinite(v).all()
    np.save(path, v)
    print(part, src, v.shape, flush=True)


def half_truth(part, key="broad"):
    if part not in DEV + ("animal", "animaldev") or part == "weak":
        raise ValueError(part)
    files = index(part)["files"]
    ref = json.loads((CACHE / part / "supervision.json").read_text())
    out = []
    for r, l, e in zip(files, counts(files), ref, strict=True):
        t = np.arange(l) * 0.5
        v = np.zeros(l, bool)
        for a, b in e[key]:
            v |= (t < b) & (t + 0.5 > a)
        assert np.array_equal(v[:-1] | v[1:], wins(e[key], r[1]))
        out.extend(v)
    return np.asarray(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--sources", nargs="+", default=["tag", "yam", "repr"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for part in a.parts:
        if part in DEV and part != "weak":
            y = half_truth(part)
            print(
                part,
                len(y),
                "rows",
                sum(y),
                "positive",
                "all unions verified",
                flush=True,
            )
        for src in a.sources:
            make(part, src, a.force)
