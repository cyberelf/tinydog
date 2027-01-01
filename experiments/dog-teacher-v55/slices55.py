"""Diagnose sensitivity by types of *reference*, never passed to a predictor."""

import json
from pathlib import Path

import numpy as np
from cache11 import index
from clean14 import usable
from error14 import gaps
from fit12 import boundaries
from learn13 import refs, truth
from learning import report, save
from paired16 import rows
from prep import anno
from prepare11 import CANINE, aslabels
from source55 import RES, ROOT
from targets import union, wins


def read(p, v, keys):
    y, z, h = rows(p)
    f = next(
        path
        for path in [ROOT.parent / f"dog-teacher-v{v}", ROOT.parent / f"v{v}"]
        if path.exists()
    )
    data = json.loads((f / "results/paired.json").read_text())[p]
    if h != data["sha256"]:
        raise ValueError("source")
    g, _st = boundaries(p)
    ok = usable(p)[g]
    if not np.array_equal(truth(p)[ok], y):
        raise ValueError("reference")
    out = {}
    for k in keys:
        u = np.asarray(z, bool)
        u[data["changes"][k]["flip"]] ^= True
        out[k] = np.zeros(len(g), bool)
        out[k][ok] = u
    return out


def home(p):
    if p not in ("room", "cal"):
        raise ValueError("training or calibration only")
    files = index(p)["files"]
    tags = aslabels([r[0] for r in files])
    g, st = boundaries(p)
    ok = usable(p)[g]
    y = truth(p)
    old = truth(p, "original")
    extra = y & ~old

    def mark(names):
        return np.concatenate(
            [
                wins(
                    union(
                        [
                            (max(0.0, a), min(n / 16000, b))
                            for a, b, t in tags[k]
                            if t in names
                        ]
                    ),
                    n,
                )
                for k, n, *_ in files
            ]
        )

    dense = mark(CANINE)
    if not np.array_equal(y, old | dense):
        raise ValueError("unexpected label")
    flags = {
        "original": old,
        "added": extra,
        "only_original": old & ~dense,
        "mixed": np.maximum.reduceat(old, st)[g] & extra,
        "new_recording": ~np.maximum.reduceat(old, st)[g] & extra,
    }
    if (flags["mixed"] & flags["new_recording"]).any():
        raise ValueError("overlap")
    for k in CANINE:
        flags[k] = mark([k]) & extra
    counts = {k: int(np.count_nonzero(m & ok)) for k, m in flags.items()}
    print(p, counts, flush=True)
    return flags, counts


def voice():
    files = index("valid")["files"]
    flags = {}
    for k in ("dog", "dog_noise"):
        d = anno("valid", tags=[k])
        flags[k] = np.concatenate([wins(d[Path(f).name], n) for f, n, *_ in files])
    a, b = flags.values()
    if not np.array_equal(a | b, truth("valid")):
        raise ValueError("labels")
    return {"dog_only": a & ~b, "mixed_only": b & ~a, "both": a & b}


def diagnose(p, flags, models):
    g, st = boundaries(p)
    ok = usable(p)[g]
    y = truth(p)
    overlap, distance = gaps(refs(p), g, st)
    present = truth(p, "dog")[g]
    fp_types = {
        "empty": ~present,
        "near": present & (distance <= 0.5),
        "far": present & (distance > 0.5),
    }
    stats = {}
    for k, z in models.items():
        base = models["anchor"]
        n = report(y[ok], z[ok])
        err = ok & (z != y)
        repaired = ok & ~err & (base != y)
        lost = err & (base == y)
        delta = np.bincount(
            g, weights=(repaired.astype(int) - lost.astype(int)), minlength=len(st)
        )
        tags = {}
        for name, m in flags.items():
            use = m & ok
            if (use & ~y).any():
                raise ValueError("not positive")
            miss = err & use
            tags[name] = {
                "positive": int(use.sum()),
                "fn": int(miss.sum()),
                "short_fn": int((miss & (overlap <= 0.35)).sum()),
                "files": len(np.unique(g[miss])),
            }
        fps = {a: int((v & err & ~y).sum()) for a, v in fp_types.items()}
        if sum(fps.values()) != n["fp"]:
            raise ValueError("FP types")
        stats[k] = {
            "total": n,
            "positive": tags,
            "false_alarms": fps,
            "files_better": int((delta > 0).sum()),
            "files_worse": int((delta < 0).sum()),
            "net_top3": int(np.sort(delta.clip(0))[-3:].sum()),
            "fixed": int(repaired.sum()),
            "regressed": int(lost.sum()),
        }
        print(
            p,
            k,
            [(key, t["fn"], t["positive"]) for key, t in list(tags.items())[:3]],
            fps,
            stats[k]["files_better"],
            stats[k]["files_worse"],
            stats[k]["net_top3"],
            flush=True,
        )
    return stats


if __name__ == "__main__":
    cal = read(
        "cal",
        52,
        [
            "anchor",
            "duration_cost_tracks_signed_contrast",
            "anchor_tracks_contrast",
            "mean",
            "inner_best",
            "inner_soft",
        ],
    )
    val = read(
        "valid",
        51,
        ["anchor", "mean_feasible", "language_time", "inner_best", "inner_soft"],
    )
    _, tr = home("room")
    h, d = home("cal")
    result = {
        "room": tr,
        "cal": d,
        "home": diagnose("cal", h, cal),
        "voice": diagnose("valid", voice(), val),
    }
    save(result, RES / "slice55.json")
