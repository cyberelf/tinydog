"""Window hypotheses from fixed training-only models for file-level training tags."""

import json
from pathlib import Path

import fit19
import learner14
import numpy as np
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learner14 import labels
from learning import report, save
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
WEAK = "domestic"
TEACHERS = ["w19_review", "w19_ref", "w14_all", "w14_near"]


def data():
    g, st = boundaries(WEAK)
    rows = usable(WEAK)
    dog = labels(WEAK, "dog")
    if len(rows) != len(st) or dog.shape != rows.shape:
        raise ValueError("file tags")
    return g, st, rows, dog


def outputs():
    g, _st, _ok, _dog = data()
    paths = [CACHE / WEAK / (k + ".npy") for k in TEACHERS]
    for k, path in zip(TEACHERS, paths, strict=True):
        method = fit19 if k.startswith("w19_") else learner14
        r = json.loads((method.RES / (k + ".json")).read_text())
        if WEAK in r["cfg"]["parts"] or r["cfg"]["target"] != "broad":
            raise ValueError("teacher training data")
        if not path.exists():
            method.apply(WEAK, k)
    z = np.column_stack([np.load(path) for path in paths])
    if len(z) != len(g) or not np.isfinite(z).all():
        raise ValueError("bad teacher")
    return z


def partial(z, mode):
    g, st, ok, dog = data()
    y = dog[g]
    if mode not in ("hard", "confidence", "negative", "soft"):
        raise ValueError(mode)
    q = expit(z.mean(1) / 1.18)
    rank = np.maximum.reduceat(q, st)[g]
    sure_negative = ~y & (q < 0.48)
    allow_positive = y & (rank >= 0.45)
    pred = (q >= 0.5) & y
    w = np.where(y, allow_positive, True).astype("f")
    if mode == "negative":
        w = sure_negative.astype("f")
    elif mode == "hard":
        pass
    else:
        w = np.where(
            y,
            allow_positive * (0.14 + 0.86 * (2 * q - 1) ** 2),
            np.where(sure_negative, 0.63, 0.06),
        )
        w *= np.exp(-0.06 * z.std(1))
    target = q * y if mode == "soft" else pred.astype("f")
    return target.astype("f"), (w * ok[g]).astype("f")


def describe():
    g, st, ok, dog = data()
    z = outputs()
    model = {}
    for k, s in zip(TEACHERS + ["mean"], list(z.T) + [z.mean(1)], strict=True):
        score = np.maximum.reduceat(s, st)[ok]
        model[k] = report(dog[ok], score >= 0)
    stats = {}
    for mode in ("hard", "confidence", "negative", "soft"):
        y, w = partial(z, mode)
        stats[mode] = {
            "active": int((w > 0).sum()),
            "total_weight": float(w.sum()),
            "positive_weight": float(w @ y),
        }
    x = {
        "files": int(ok.sum()),
        "flagged": int((~ok).sum()),
        "windows": int(ok[g].sum()),
        "tagged": int(dog[ok].sum()),
        "prior": model,
        "weight": stats,
    }
    save(x, RES / "anchors26.json")
    print(x, flush=True)


if __name__ == "__main__":
    describe()
