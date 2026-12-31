"""High-recall rule search. The fits never open a test or fresh score or label."""

import sys
from functools import lru_cache

import numpy as np
from audio4 import ROOT, R, dump
from extract import features, score
from groups import part
from grow import grow
from prepare6 import index
from support import FRONT, LEVELS, TRAIN, cutoff, labels

DEV = ["valid", "cal"]
PLANS = [
    # domain weights, positive multiplier, emphasis on short annotations, emphasis on previously missed positives
    ((1, 0.65, 0.12, 0.42, 0.08), 1.6, 0, 0),
    ((1, 1.6, 0.19, 0.8, 0.15), 1.7, 0.7, 0),
    ((1, 2.1, 0.21, 0.72, 0.21), 1.2, 0.2, 1.3),
    ((1, 1.25, 0.14, 0.36, 0.24), 2.0, 1.4, 1.1),
    ((1, 2.5, 0.4, 0.90, 0.35), 1.0, 0.15, 0),
]


@lru_cache
def first(k):
    return index(k)["offsets"] == 0


def carry(z, margin, is_start):
    if margin < 0:
        return z
    prev = np.r_[z[:1], z[:-1]]
    return np.where(is_start, z, np.maximum(z, prev - margin))


def summary(z, levels=LEVELS):
    results = {}
    for r in levels:
        cut = cutoff(z, r)
        stats = {}
        for k in DEV:
            y = labels(k)
            passed = z[k] >= cut
            tp = int((passed & y).sum())
            assert tp * 1000 >= r * y.sum()
            stats[k] = {
                "recall": float(tp / y.sum()),
                "tp": tp,
                "positive": int(y.sum()),
                "skip": float(1 - passed.mean()),
            }
        results[str(r)] = {"cut": cut, **stats}
    return results


def selection_value(t):
    return sum(
        w * (0.45 * t[str(r)]["valid"]["skip"] + 0.55 * t[str(r)]["cal"]["skip"])
        for r, w in [(990, 0.65), (995, 0.20), (980, 0.15)]
    )


def training(kind):
    x = np.concatenate([features(k, kind) for k in TRAIN])
    y = np.concatenate([labels(k) for k in TRAIN])
    dur = np.concatenate([part(k)["duration"] for k in TRAIN])
    pilot = grow(
        x, y, np.ones(len(y), "f"), 3, 64, 21147, lr=0.2, try_n=50, batch=17700
    )
    hard = 1 / (1 + np.exp(score(x, pilot, 3) / 128))
    recipes = []
    for sources, pos, short, focus in PLANS:
        w = np.concatenate([np.full(len(labels(k)), v) for v, k in zip(sources, TRAIN)])
        w[y] *= pos * (1 + short * (dur[y] <= 0.2) + focus * hard[y])
        recipes.append((w / w.mean()).astype("f"))
    return x, y, recipes


def find(kind):
    x, y, recipes = training(kind)
    X = {k: features(k, kind) for k in DEV}
    budget = 1024 if kind == "raw" else 2048
    live = []
    winner = None
    for i, w in enumerate(recipes):
        for depth in [2, 3, 4, 5]:
            nmax = budget // (2 * depth + (1 << depth))
            for seed in [7611, 12714, 28677]:
                nt = min(200, nmax)
                trees = grow(
                    x,
                    y,
                    w,
                    depth,
                    nt,
                    seed,
                    lr=0.21 if depth <= 3 else 0.16,
                    reg=2.8,
                    batch=17408,
                    try_n=44,
                )
                for n in sorted(
                    {
                        min(nt, v)
                        for v in (14, 22, 32, 42, 56, 70, 85, 110, 140, 180, nt)
                    }
                ):
                    prog = trees[:n]
                    z = {k: score(X[k], prog, depth) for k in DEV}
                    for margin in (-1, 0, 96, 224, 384):
                        a = {k: carry(z[k], margin, first(k)) for k in DEV}
                        t = summary(a, (990, 995, 980))
                        val = selection_value(t)
                        spec = {
                            "profile": i,
                            "depth": depth,
                            "count": n,
                            "seed": seed,
                            "margin": margin,
                            "table_bytes": prog.nbytes,
                            "objective": val,
                        }
                        live.append(
                            [
                                i,
                                depth,
                                n,
                                seed,
                                margin,
                                prog.nbytes,
                                val,
                                t["990"]["valid"]["skip"],
                                t["990"]["cal"]["skip"],
                            ]
                        )
                        if winner is None or (val, -prog.nbytes, margin < 0) > (
                            winner["objective"],
                            -winner["table_bytes"],
                            winner["margin"] < 0,
                        ):
                            winner = {
                                **spec,
                                "deploy": summary(a),
                                "trees": prog.tolist(),
                            }
        print(
            "leader", kind, i, winner["objective"], winner["deploy"]["990"], flush=True
        )
    dump(
        R / (kind + "_search.json"),
        {
            "columns": [
                "profile",
                "depth",
                "count",
                "seed",
                "margin",
                "bytes",
                "objective",
                "skip_bark",
                "skip_home",
            ],
            "tries": live,
        },
    )
    dump(ROOT / "models" / (kind + ".json"), winner)
    print(
        "selected",
        kind,
        len(live),
        {k: v for k, v in winner.items() if k != "trees"},
        flush=True,
    )


if __name__ == "__main__":
    for tag in sys.argv[1:] or FRONT:
        find(tag)
        if tag == "mel":
            import shutil

            shutil.copyfile(ROOT / "models/mel.json", ROOT / "models/mel_first.json")
            shutil.copyfile(R / "mel_search.json", R / "mel_first_search.json")
