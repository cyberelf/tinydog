"""Evaluate independent FSD50K cues against frozen development decisions only."""

from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np
from blend76 import STORE
from data86 import get
from file91 import KEYS, RES, TMP
from fit12 import boundaries
from learn13 import truth
from learning import report, save
from lock72 import TAG
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class Sample:
    part: str
    mask: np.ndarray
    file: np.ndarray
    y: np.ndarray | None
    label: np.ndarray
    anchor: np.ndarray


def dev():
    with np.load(STORE / "valid.npz") as d:
        z = d["either"]
    g, st = boundaries("valid")
    yield Sample(
        "valid", np.ones(len(st), bool), g, truth("valid"), truth("valid", "dog"), z
    )
    for d in get():
        p = TAG if d.title == "history" else d.title
        yield Sample(p, d.mask, d.file, d.y, d.label, d.base)


def views(p, mask, keys):
    both = {}
    for k in keys:
        with np.load(TMP / (p + "_" + k + ".npz")) as f:
            both[k] = np.column_stack([f[name][mask] for name in ("all", "cat")])
    both["ensemble"] = np.mean(list(both.values()), 0)
    return both


def adjust(z, g, e):
    a, b = e[g, 0].clip(-5, 5), e[g, 1].clip(-5, 5)
    agree = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    n = np.bincount(g)
    s = n.cumsum() - n
    peak = np.maximum.reduceat(z, s)[g]
    hot = np.where(peak > 0.8, 1.0, 0.0)
    return {
        "soft": z + 0.20 * a,
        "species": z + 0.15 * b,
        "both": z + 0.20 * agree,
        "positive": z + 0.35 * np.maximum(agree, 0) * (1 - hot),
        "negative": z + 0.25 * np.minimum(agree, 0) * (1 - hot),
        "uncertain": z + 0.30 * agree * expit(1 - peak),
        "mixed": z + 0.16 * a + 0.09 * b,
        "confirm": z + 0.3 * agree * (np.sign(agree) != np.sign(z)),
    }


def score(q, z):
    n = np.bincount(q.file)
    f = np.maximum.reduceat(z, n.cumsum() - n)
    y = q.label
    out = {"files": report(y, f >= 0), "empty_fp": int(((z >= 0) & ~y[q.file]).sum())}
    if q.y is not None:
        out["windows"] = report(q.y, z >= 0)
    return out


def evaluate(keys, experiment):
    info = {}
    for q in dev():
        old = score(q, q.anchor)
        data = views(q.part, q.mask, keys)
        result = {"anchor": old}
        files = {}
        for k, z in data.items():
            a = z[:, 0]
            files[k] = dict(
                ap=float(average_precision_score(q.label, a)),
                auc=float(roc_auc_score(q.label, a)),
                raw=report(q.label, a >= 0),
            )
            for style, r in adjust(q.anchor, q.file, z).items():
                result[k + "_" + style] = score(q, r)
        print(
            q.part,
            len(q.label),
            len(q.file),
            "AP",
            round(files["ensemble"]["ap"], 4),
            flush=True,
        )
        for k, v in result.items():
            if k == "anchor" or k.startswith("ensemble_"):
                m = v.get("windows", v["files"])
                print(k, m["tp"], m["fp"], m["fn"], v["empty_fp"], flush=True)
        info[q.part] = {"results": result, "direct": files}
    save(info, RES / (experiment + "91.json"))


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=KEYS)
    ap.add_argument(
        "--stage", choices=["fast", "four", "medium", "full"], required=True
    )
    a = ap.parse_args()
    evaluate(a.keys, a.stage)
