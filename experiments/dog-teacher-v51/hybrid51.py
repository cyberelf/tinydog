"""Combine four acoustic changes and protect selection with nested channel folds."""

import argparse
import json
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
from agreement28 import reference
from chain50 import map_sequence
from combine11 import groups
from damage34 import VSCENE
from disagree49 import corrections, inputs, record_map
from factor12 import fit, scores
from factor13 import collect
from fit12 import boundaries
from gated15 import REFERENCE
from learn13 import truth
from learning import report, save, threshold
from rank28 import adjust, splits
from record16 import Record
from residual41 import panels
from sklearn.model_selection import StratifiedGroupKFold
from switch18 import styles
from uncertainty19 import run
from voicegate13 import matrix

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
CASES = list(product([False, True], repeat=4))


def tag(c):
    return (
        "_".join(
            k
            for k, b in zip(("language", "gap", "tracks", "time"), c, strict=True)
            if b
        )
        or "anchor"
    )


class Vocal:
    def __init__(self):
        p = "valid"
        self.g, self.st = boundaries(p)
        self.y = truth(p)
        self.cy = truth(p, "dog")
        self.sources = groups(p)
        self.clip = {
            k: matrix(p, VSCENE + ([f"v29_lang{i}" for i in range(4)] if k else []))
            for k in [False, True]
        }
        self.time = {}
        for lang, track, bump in product([False, True], repeat=3):
            extra = (
                ([f"b29_lang{i}" for i in range(4)] if lang else [])
                + (["b39_guard"] if track else [])
                + (["b18_chain"] if bump else [])
            )
            self.time[lang, track, bump] = matrix(p, REFERENCE + extra)
        x, g, st = inputs(p)
        self.gap = record_map(x["gap"], st, g)
        self.extra = collect(p, panels(True)["context"])
        self.buckets = []
        n = np.bincount(g)
        for l in np.unique(n):
            self.buckets.append(st[n == l, None] + np.arange(l))
        assert np.array_equal(g, self.g)

    def train(self, tr):
        cy, y = self.cy, self.y
        ii = tr[self.g]
        if np.intersect1d(self.sources[ii], self.sources[~ii]).size:
            raise ValueError("channel contamination")
        use = (tr & cy)[self.g]
        cf = {}
        tf = {}

        def base(x, labels, m, ridge):
            k = x.shape[1]
            return scores(
                x, fit(x[m], labels[m], np.ones(m.sum()), np.ones(k) / k, ridge)
            )

        for lang, cl in self.clip.items():
            a = base(cl, cy, tr, 0.012)
            cf[lang, False] = a[self.g]
            cf[lang, True] = (a + corrections(a, cl, self.gap, tr, cy, 0.07))[self.g]
        for (lang, track, bump), x in self.time.items():
            a = base(x, y, use, 0.006)
            tf[lang, track, bump, False] = a
            tf[lang, track, bump, True] = a + corrections(
                a, x, self.extra, use, y, 0.035
            )
        z = np.empty((len(CASES), 2, len(y)))
        for i, (lang, gap, track, tempo) in enumerate(CASES):
            for j in range(2):
                raw = adjust(tf[lang, track, bool(j), tempo], cf[lang, gap], True)
                z[i, j] = raw - threshold(raw[ii], y[ii])[0]
        return z

    def enforce(self, z):
        result = np.full_like(z, np.nan)
        for ix in self.buckets:
            q = z[ix]
            ok = np.isfinite(q).all(1)
            if not np.array_equal(ok, np.isfinite(q).any(1)):
                raise ValueError("partial recording")
            if ok.any():
                flags = map_sequence(np.zeros((int(ok.sum()), q.shape[1] + 1)), q[ok])
                result[ix[ok]] = np.where(flags, 1.0, -1.0)
        return result

    def combine(self, raw):
        return np.stack([styles(z, r, self.g, self.st)["confirmed"] for z, r in raw])

    def choose(self, oof, mask):
        use = mask[self.g]
        z = self.combine(oof)
        if not np.array_equal(np.isfinite(z), np.tile(use, (len(z), 1))):
            raise ValueError("inner")
        y = self.y[use]
        values = []
        for t in (-0.10, 0.0, 0.10):
            sel = z[:, use] >= t
            tp = sel[:, y].sum(1)
            p = tp / np.maximum(1, sel.sum(1))
            r = tp / y.sum()
            values.append(
                0.75 * np.minimum(p, r) + 0.25 * 2 * tp / (sel.sum(1) + y.sum())
            )
        avg = np.mean(values, axis=0)
        best = int(np.argmax(avg - 0.00035 * np.asarray([sum(k) for k in CASES])))
        soft = np.exp((avg - avg.max()) / 0.002)
        return best, soft / soft.sum()

    def cross(self, fc, log=False):
        r = np.full((len(CASES), 2, len(self.g)), np.nan)
        inner = np.full((5, *r.shape), np.nan)
        allowed = np.zeros(len(self.g))
        picks = []
        for i in range(5):
            held = (fc == i)[self.g]
            raw = self.train(fc != i)
            r[:, :, held] = raw[:, :, held]
            allowed += held
        if not np.all(allowed == 1):
            raise ValueError("coverage")
        for i, j in combinations(range(5), 2):
            raw = self.train((fc != i) & (fc != j))
            for a, b in [(i, j), (j, i)]:
                held = (fc == b)[self.g]
                inner[a][:, :, held] = raw[:, :, held]
        fixed = np.full((2, len(self.g)), np.nan)
        smooth = fixed.copy()
        for i in range(5):
            k, w = self.choose(inner[i], fc != i)
            m = (fc == i)[self.g]
            fixed[:, m] = r[k][:, m]
            smooth[:, m] = np.einsum("ijk,i->jk", r[:, :, m], w)
            picks.append(tag(CASES[k]))
        if log:
            print("nested", picks, time.strftime("%T"), flush=True)
        return np.concatenate([r, np.stack([fixed, smooth, r.mean(0)])]), picks

    def evaluate(self, folds, log=False):
        q = [self.cross(f, log) for f in folds]
        v = np.mean([r for r, _ in q], 0)
        plain = self.combine(v)
        labels = [tag(c) for c in CASES] + ["inner_best", "inner_soft", "mean"]
        z = {}
        info = {}
        for name, s in zip(labels, plain, strict=True):
            for k, x in [(name, s), (name + "_feasible", self.enforce(s))]:
                z[k] = x
                info[k] = report(self.y, x >= 0)
                if log:
                    print(k, *[info[k][a] for a in ["tp", "fp", "fn"]], flush=True)
        return info, z, [r for _, r in q]


def compute(obj):
    info, z, choices = obj.evaluate([fc for fc, _ in splits("valid")], True)
    if not np.allclose(z["anchor"], reference("valid"), atol=1.0e-6):
        raise ValueError("anchor")
    for k, name, label in [
        ("language", "v29/results/voiceprobes29.json", "together"),
        ("gap", "v49/results/valid_disagreement49.json", "gap_clip"),
        ("time", "v41/results/valid_adjust41.json", "context_signed"),
        ("tracks", "v39/results/voice39.json", "guard"),
        ("anchor_feasible", "v50/results/valid_chain50.json", "feasible"),
    ]:
        v, _, file = name.split("/")
        path = ROOT.parent / v / "results" / file
        if not path.exists():
            path = ROOT.parent / ("dog-teacher-" + v) / "results" / file
        row = json.loads(path.read_text())
        if v == "v39":
            row = row["results"]
        row = row[label]
        if "oof" in row:
            row = row["oof"]
        if "total" in row:
            row = row["total"]
        if row != info[k]:
            raise ValueError(("discrepancy", k, row, info[k]))
    name = "voice51"
    save({"results": info, "inner": choices}, RES / (name + ".json"))
    rec = Record(ROOT)
    for k, raw in z.items():
        rec.put("valid", k, raw, [name, "results", k])
    rec.finish()
    run(
        ROOT,
        [
            ("valid", "anchor", k)
            for k in [
                "inner_best",
                "inner_soft",
                "mean",
                "mean_feasible",
                "language_gap_time",
                "language_gap_tracks_time_feasible",
            ]
        ],
        "intervals51",
    )


def repeat(obj):
    results = []
    for start in range(5101, 5131, 3):
        folds = []
        for j in range(start, start + 3):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=j)
            f = np.full(len(obj.g), -1)
            for i, (_, test) in enumerate(cv.split(obj.g, obj.y, obj.sources)):
                f[test] = i
            if not np.array_equal(f[obj.st][obj.g], f) or (f < 0).any():
                raise ValueError("folds")
            folds.append(f[obj.st])
        info, _, _ = obj.evaluate(folds)
        compact = {k: [r[a] for a in ["tp", "fp", "fn"]] for k, r in info.items()}
        print(
            start,
            compact["anchor"],
            compact["inner_soft"],
            compact["mean_feasible"],
            flush=True,
        )
        results.append({"first_seed": start, "results": compact})
    save(results, RES / "repeat51.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", choices=["fit", "repeat"])
    args = ap.parse_args()
    obj = Vocal()
    for name in args.jobs:
        (compute if name == "fit" else repeat)(obj)
