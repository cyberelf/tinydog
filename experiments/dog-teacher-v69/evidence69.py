"""Separate changes in audibility from the fraction of energy in the target stem."""

import argparse

import numpy as np
from assets69 import RES
from clean14 import usable
from encode69 import TAGS, read
from fit12 import boundaries
from learn13 import truth
from learning import save
from sklearn.metrics import average_precision_score


def acoustic(x, kind, g, st):
    raw, stem, rest = x.transpose(1, 0, 2)

    def vector(z):
        return np.column_stack(
            [np.sqrt(z[:, : len(TAGS)].clip(0, 1)), z[:, len(TAGS) :]]
        )

    if kind in ("input", "stem", "rest"):
        return vector({"input": raw, "stem": stem, "rest": rest}[kind])
    diffs = np.column_stack([vector(stem) - vector(raw), vector(raw) - vector(rest)])
    if kind == "delta":
        return diffs
    both = np.column_stack([vector(raw), vector(stem), vector(rest), diffs])
    if kind == "all":
        return both
    if kind != "context":
        raise ValueError(kind)
    groups = []
    for v in (raw, stem, rest):
        groups.extend(
            [
                v[:, 69:76].max(1),
                v[:, 69],
                v[:, 70],
                v[:, 76:81].max(1),
                v[:, 0],
                v[:, len(TAGS)],
            ]
        )
    a = np.column_stack(groups)
    u = np.arange(len(g))
    left = np.maximum(st[g], u - 1)
    right = np.minimum(np.r_[st[1:], len(g)][g] - 1, u + 1)
    return np.column_stack(
        [both, a, np.maximum.reduceat(a, st)[g] - a, a[left] - a, a[right] - a]
    )


def features(p, k):
    g, st = boundaries(p)
    x = read(p)
    if len(g) != len(x):
        raise ValueError("owner")
    return acoustic(x, k, g, st)


def score(p):
    g, st = boundaries(p)
    x = read(p)
    ok = usable(p)[g]
    y = truth(p)[ok]
    off = len(TAGS)
    raw, stem, rest = x.transpose(1, 0, 2)
    out = {}
    for name, v in zip(
        ("original", "target", "residual"), [raw, stem, rest], strict=True
    ):
        out[name] = v[:, 69:76].max(1)
    out["target_gain"] = out["target"] - out["original"]
    out["removed"] = out["original"] - out["residual"]
    out["ratio"] = stem[:, off] - raw[:, off]
    out["level"] = stem[:, off]
    out["mixed"] = np.sqrt(out["target"] * out["original"])
    out["conditioned"] = out["mixed"] * np.exp(0.25 * out["ratio"].clip(-14, 0))
    out["positive"] = out["target"] / (1.0 + out["residual"])
    out["positive_level"] = out["positive"] * np.exp(0.25 * out["ratio"].clip(-14, 0))
    out["speech"] = stem[:, 0]
    pairs = {}
    for k, s in out.items():
        v = s[ok]
        if not np.isfinite(v).all():
            raise ValueError(k)
        pairs[k] = dict(
            ap=float(average_precision_score(y, v)),
            positive_median=float(np.median(v[y])),
            negative_median=float(np.median(v[~y])),
        )
        print(p, k, round(pairs[k]["ap"], 5), flush=True)
    if p == "cal":
        # These development examples were previously audited for quiet dog sounds.
        for i in [65, 128, 307]:
            print(
                i,
                *[
                    (k, round(float(out[k][g == i].max()), 4))
                    for k in ["original", "target", "residual", "ratio"]
                ],
                flush=True,
            )
    save(pairs, RES / (p + "_stem69.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=("valid", "cal"))
    for p in ap.parse_args().parts:
        score(p)
