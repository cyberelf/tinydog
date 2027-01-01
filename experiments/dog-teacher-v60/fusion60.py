"""Nested source-disjoint residual gating on top of the V51 and V52 means."""

import argparse
import json
import time
from itertools import combinations

import numpy as np
from gate60 import RES, ROOT, blend, load, modes
from home52 import Family
from hybrid51 import Vocal
from learning import report, save
from rank28 import splits
from record16 import Record
from uncertainty19 import run


class Experiment:
    def __init__(self, p):
        self.p = p
        self.voice = p == "valid"
        self.model = Vocal() if self.voice else Family()
        d = self.model
        self.ng = len(d.g)
        self.x, self.n = load(p)
        self.y = d.y.copy()
        self.names = modes(self.x)
        self.source_weight = np.ones(len(d.y))
        if not self.voice:
            a, h = load("weak")
            self.n = np.r_[self.n, h]
            self.x = {k: np.vstack([v, a[k]]) for k, v in self.x.items()}
            self.y = np.r_[d.y, np.zeros(len(d.h), dtype=bool)]
            # Full clip labels are known for training folds only. No weak
            # recording (positive or negative) contributes to the time loss.
            self.source_weight = np.r_[
                np.where(d.cy[d.g], 1.0, 0.3), np.zeros(len(d.h))
            ]
        if self.n.sum() != len(self.y):
            raise ValueError("dimension")

    def cross(self, fc, fw, alpha):
        d = self.model
        group = fc[d.g] if self.voice else np.r_[fc[d.g], fw[d.h]]

        def compute(ex):
            tr = (fc >= 0) & ~np.isin(fc, ex)
            if self.voice:
                return d.train(tr).mean(0)
            w = (fw >= 0) & ~np.isin(fw, ex)
            return d.train(tr, w).mean(0, keepdims=True)

        inner = np.full((5, len(group)), np.nan)
        # Each inner score is learned with both its own and the outer group missing.
        for j, k in combinations(range(5), 2):
            raw = compute([j, k])
            s = d.combine(raw[None])[0] if self.voice else raw[0]
            for a, b in [(j, k), (k, j)]:
                m = group == b
                inner[a, m] = s[m]
        result = np.full((len(self.names), 2 if self.voice else 1, len(group)), np.nan)
        for j in range(5):
            te = group == j
            tr = (group >= 0) & ~te
            if not np.array_equal(np.isfinite(inner[j]), tr):
                raise ValueError("nested")
            outer = compute([j])
            v = d.combine(outer[None])[0] if self.voice else outer[0]
            z = np.where(te, v, inner[j])
            use = tr & (self.source_weight > 0)
            delta = blend(self.x, self.n, z, use, te, self.y, self.source_weight, alpha)
            result[:, :, te] = outer[None, :, te] + delta[:, None, :]
        if not np.array_equal(
            np.isfinite(result), np.broadcast_to(group >= 0, result.shape)
        ):
            raise ValueError("fold coverage")
        return result

    def evaluate(self, divisions, alpha=0.012):
        d = self.model
        prediction = np.mean([self.cross(fc, fw, alpha) for fc, fw in divisions], 0)
        info, decisions = {}, {}
        if self.voice:
            for k, v in zip(self.names, d.combine(prediction), strict=True):
                for name, val in [(k, v), (k + "_feasible", d.enforce(v))]:
                    info[name] = {"total": report(d.y, val >= 0)}
                    decisions[name] = {"valid": val}
        else:
            ok, other = d.ok
            for k, row in zip(self.names, prediction[:, 0], strict=True):
                q, r = np.split(row, [self.ng])
                peak = np.maximum.reduceat(r, d.e.st)
                info[k] = {
                    "total": report(d.y[ok[d.g]], q[ok[d.g]] >= 0),
                    "weak": report(d.wy[other], peak[other] >= 0),
                    "negative_windows": int((r[d.negative] >= 0).sum()),
                }
                decisions[k] = {"cal": q, "weak": peak}
        return info, decisions


def name(p):
    return "voice60" if p == "valid" else "home60"


def compare(obj):
    p = obj.p
    info, decisions = obj.evaluate(splits(p))
    folder = 51 if obj.voice else 52
    path = next(
        q
        for q in [ROOT.parent / f"v{folder}", ROOT.parent / f"dog-teacher-v{folder}"]
        if q.is_dir()
    )
    original = json.loads(
        (
            path / "results" / ("voice51.json" if obj.voice else "home52.json")
        ).read_text()
    )["results"]["mean"]
    assert info["anchor"]["total"] == (original if obj.voice else original["total"])
    for k, r in info.items():
        v = r["total"]
        print(
            p,
            k,
            v["tp"],
            v["fp"],
            v["fn"],
            r.get("negative_windows", ""),
            time.strftime("%T"),
            flush=True,
        )
    save({"results": info}, RES / (name(p) + ".json"))
    return decisions


def record(parts):
    rec = Record(ROOT)
    pairs = []
    for p in parts:
        obj = Experiment(p)
        for k, per in compare(obj).items():
            for part, v in per.items():
                rec.put(
                    part,
                    k,
                    v,
                    [name(p), "results", k, "weak" if part == "weak" else "total"],
                )
                if k in obj.names[1:]:
                    pairs.append((part, "anchor", k))
    rec.finish()
    run(ROOT, pairs, "intervals60")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=("valid", "cal", "record"))
    for step in ap.parse_args().steps:
        if step == "record":
            record(["valid", "cal"])
        else:
            compare(Experiment(step))
