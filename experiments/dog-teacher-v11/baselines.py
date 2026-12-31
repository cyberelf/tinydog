"""Reconstruct V8 and V9 floating scores as references, never from saved target columns."""

import argparse
import json
from pathlib import Path

import numpy as np
import precision9
from cache11 import index
from context import apply, cues
from domain8 import make_features
from frames import CACHE
from refine8 import logits, rules
from targets import wins


def names(part):
    return np.repeat(
        [z[0] for z in index(part)["files"]],
        [max(1, 1 + (z[1] - 16000) // 8000) for z in index(part)["files"]],
    )


def build_scores(n, a, b, c, d, p, q, v8, fold=None):
    x = make_features(n, a, b, c, d, p)
    q = q + 0.06
    r = {"v6": q}
    params = json.loads((v8 / "choice8.json").read_text())["modes"]
    for kind in ("wide8", "base8", "vocal8"):
        cfg = params[kind]
        z = logits(kind, x, v8)
        r[kind + "_margin"] = z
        r[kind] = rules(q, z, cfg["style"], cfg["alpha"]) - cfg["threshold"]
    m, guard = precision9.evidence(
        n, q, r["wide8_margin"], r["wide8"], (c + d) / 2, a, b, p
    )
    cfg = json.loads((v8 / "choice9.json").read_text())
    if fold is None:
        r.update(precision9.run(cfg, m, guard, root=v8))
    else:
        from catboost import CatBoostClassifier

        if not np.array_equal(np.unique(fold), np.arange(5)):
            raise ValueError("folds")
        raw = np.zeros(len(n))
        for j in range(5):
            ix = fold == j
            head = CatBoostClassifier().load_model(str(v8 / ("guard9_%d.cbm" % j)))
            raw[ix] = head.predict(
                m[ix], prediction_type="RawFormulaVal", thread_count=2
            )
        for name, params in cfg["modes"].items():
            r[name] = (
                precision9.corrected(m, guard, raw, params["weight"], params["penalty"])
                - params["threshold"]
            )
    r["guard"] = guard
    return r


def load_raw(part, v8):
    base = CACHE / part
    n = names(part)
    v6 = v8.parent / "dog-teacher-v6" / "results"
    fold = None
    if part in ("cal", "valid"):
        with np.load(v6 / "oof.npz") as o:
            pick = o["house"] == (part == "cal")
            ordered = o["paths"][pick]
            if part == "cal":
                fold = o["fold"][pick]
    elif part in ("fresh", "test"):
        with np.load(v6 / (part + "_second.npz")) as o:
            ordered = o["paths"]
    else:
        raise ValueError("V6 reference unavailable")
    if not np.array_equal(n, ordered):
        raise ValueError(part)
    with np.load(v6 / (part + "_evidence.npz")) as db:
        q = apply(
            cues({k: a.astype("d") for k, a in db.items()}, n), [0.1, 0.0, 0.32, 0.0]
        )
    return build_scores(
        n,
        *[
            np.load(base / (k + ".npy"))
            for k in ("atst", "passt", "mn10", "mn40", "yam")
        ],
        q,
        v8,
        fold,
    )


def training_truth(part, label="broad"):
    if part not in ("room", "cal", "extra", "strong", "valid", "animal", "animaldev"):
        raise ValueError(part)
    records = index(part)["files"]
    ref = json.loads((CACHE / part / "supervision.json").read_text())
    return np.concatenate(
        [wins(e[label], r[1]) for r, e in zip(records, ref, strict=True)]
    )


def report(y, z):
    tp = int((z & y).sum())
    fp = int((z & ~y).sum())
    fn = int((~z & y).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=p,
        recall=r,
        f1=2 * tp / max(1, int(y.sum() + z.sum())),
        achieved=min(p, r) >= 0.95,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--v8", type=Path, required=True)
    arg = ap.parse_args()
    for part in arg.parts:
        r = load_raw(part, arg.v8)
        np.savez(CACHE / part / "legacy.npz", **r)
        if part in ("cal", "valid"):
            y = training_truth(part)
            for k in ("v6", "base8", "wide8", "vocal8", "joint9", "precision9"):
                u = report(y, r[k] >= 0)
                print(
                    part,
                    k,
                    *(round(u[t] * 100, 2) for t in ("precision", "recall", "f1")),
                )
