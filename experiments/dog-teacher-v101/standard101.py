"""Measure raw rank of existing per-frame classifiers on development audio."""

from pathlib import Path
import numpy as np
from eval91 import dev
from fit12 import boundaries
from learning import save
from sklearn.metrics import average_precision_score
from tables11 import maps
from time95 import align, pool

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TMP = Path("local101")
KEYS = ("atst", "passt", "cp_atst", "cp_passt", "cp_beats", "asit", "asbeats", "m2d")
PARTS = ("valid", "cal", "anonymous72")


def slim(x, k):
    if k.startswith("cp_"):
        return x[..., :3]
    if k in ("atst", "passt"):
        x = x[..., 768:]
    return x[..., :20]


def get(p, k):
    return slim(maps(p, [k])[0], k).astype("f")


def cues(k, x):
    if k.startswith("cp_"):
        return dict(dog=x[:, 0], contrast=x[:, 0] - 0.35 * x[:, 1])
    d = x[:, :8].max(1)
    return dict(
        dog=d,
        detail=x[:, 1:8].max(1),
        generic=x[:, 0],
        contrast=d - 0.35 * x[:, 10:12].max(1),
    )


def run():
    out = {}
    for q in dev():
        p = q.part
        if p not in PARTS:
            continue
        sel = q.mask[boundaries(p)[0]]
        idx, w = align(p)
        out[p] = {}
        for key in KEYS:
            x = get(p, key)
            results = {}
            for name, a in cues(key, x).items():
                v = pool(a, idx, w)
                for tag, z in zip(("peak", "average", "soft"), v, strict=True):
                    results[name + "_" + tag] = float(
                        average_precision_score(q.y, z[sel])
                    )
            out[p][key] = results
            print(
                p,
                key,
                x.shape,
                round(results["dog_peak"], 4),
                max(results, key=results.get),
                round(max(results.values()), 4),
                flush=True,
            )
    save(out, RES / "standard101.json")


if __name__ == "__main__":
    run()
