"""Logistic detection with explicit within-recording pair ranking."""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from check27 import settings
from clean14 import usable
from compare21 import describe
from fit12 import boundaries
from learn13 import truth
from learner14 import BASE, HOUSE, sample
from learning import save
from record16 import Record
from record24 import add
from scipy.special import expit
from trees27 import apply as deploy
from trees27 import score
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
BRANCHES = {
    "b63": ("valid", ["strong"]),
    "w63": ("cal", ["room"]),
    "w63more": ("cal", HOUSE),
}
# pair mode, loss weight, logit margin, emphasis on both individual members
MODES = {
    "plain": ("any", 0.0, 0.0, 0.0),
    "within": ("any", 1.0, 0.0, 0.0),
    "gap": ("any", 1.0, 2.0, 0.0),
    "heavy": ("any", 3.0, 2.0, 0.0),
    "edge": ("edge", 1.0, 2.0, 0.0),
    "adjacent": ("edge", 0.0, 0.0, 1.0),
}


class Objective:
    def __init__(self, y, w, n, mode):
        scope, alpha, self.margin, extra = MODES[mode]
        if np.sum(n) != len(y) or np.min(n) <= 0:
            raise ValueError("file span")
        starts = np.cumsum(n) - n
        p, q, r = [], [], []
        for i, t in zip(starts, n, strict=True):
            v = np.flatnonzero(y[i : i + t]) + i
            u = np.flatnonzero(~y[i : i + t]) + i
            if not len(u) * len(v):
                continue
            a, b = np.repeat(v, len(u)), np.tile(u, len(v))
            select = np.abs(a - b) == 1 if scope == "edge" else np.ones(len(a), bool)
            a, b = a[select], b[select]
            if not len(a):
                raise ValueError("missing transitions")
            p.append(a)
            q.append(b)
            # harmonic group size prevents long, balanced files dominating quadratically
            weight = np.sqrt(w[a] * w[b])
            r.append(weight * (2.0 / t if scope == "any" else 1.0))
        self.y = y.astype(float)
        self.i, self.j, wt = [
            np.concatenate(x) if x else np.empty(0, dtype=dtype)
            for x, dtype in zip((p, q, r), (int, int, float), strict=True)
        ]
        g = np.repeat(np.arange(len(n)), n)
        assert (
            (g[self.i] == g[self.j]).all() and y[self.i].all() and not y[self.j].any()
        )
        self.w = w + extra * (self.reduce(wt, 1.0))
        self.weight = wt * alpha
        self.enabled = alpha != 0.0

    def reduce(self, v, sign):
        n = len(self.y)
        return np.bincount(self.i, weights=v, minlength=n) + sign * np.bincount(
            self.j, weights=v, minlength=n
        )

    def value(self, z):
        return self.w @ np.logaddexp(
            0.0, (1.0 - 2.0 * self.y) * z
        ) + self.weight @ np.logaddexp(0.0, self.margin + z[self.j] - z[self.i])

    def __call__(self, z, _data=None):
        s = expit(z)
        grad = self.w * (s - self.y)
        h = self.w * s * (1.0 - s)
        if self.enabled:
            q = expit(self.margin + z[self.j] - z[self.i])
            grad -= self.reduce(q * self.weight, -1.0)
            h += self.reduce(q * (1.0 - q) * self.weight, 1.0)
        return grad, h


def proof():
    rng = np.random.default_rng(6301)
    for n in ([1, 2, 3, 5, 18], [4, 6, 3]):
        y = rng.normal(size=sum(n)) > 0
        for labels in [y, np.zeros_like(y), np.ones_like(y)]:
            for mode in MODES:
                a = Objective(labels, rng.uniform(0.2, 2.0, len(y)), n, mode)
                z = rng.normal(size=len(y))
                g, h = a(z)
                for i, d in enumerate(np.eye(len(z)) * 1e-5):
                    np.testing.assert_allclose(
                        g[i], (a.value(z + d) - a.value(z - d)) / 2e-5, atol=1e-7
                    )
                    np.testing.assert_allclose(
                        h[i], (a(z + d)[0][i] - a(z - d)[0][i]) / 2e-5, atol=1e-7
                    )
    print("36 objectives, first and second derivatives OK", flush=True)


def apply(p, key):
    return deploy(p, key, dest=RES, weights=MODELS)


def train(b):
    target, parts = BRANCHES[b]
    base = dict(
        parts=parts,
        cols=BASE,
        tree="lgb",
        vocal=target == "valid",
        mode="full",
        target="broad",
        view="",
        mix=True,
    )
    x, y, w = [
        np.concatenate(rows)
        for rows in zip(*(sample(p, base) for p in parts), strict=True)
    ]
    n = np.concatenate([np.bincount(boundaries(p)[0])[usable(p)] for p in parts])
    labels = np.concatenate([truth(p)[usable(p)[boundaries(p)[0]]] for p in parts])
    if not np.array_equal(labels, y):
        raise ValueError("order")
    print(b, x.shape, int(y.sum()), time.strftime("%T"), flush=True)
    for mode in MODES:
        key = b + "_" + mode
        cfg = dict(base, key=key, ranking=list(MODES[mode]))
        dest = RES / (key + ".json")
        if dest.exists():
            assert json.loads(dest.read_text())["cfg"] == cfg
            continue
        obj = Objective(y, w, n, mode)
        names = []
        trees = []
        for seed, depth in [(1901, 5), (1907, 6), (1913, 7)]:
            params = dict(
                objective=obj,
                metric="None",
                learning_rate=0.055,
                num_leaves=2 ** (depth - 1) - 1,
                min_data_in_leaf=30,
                lambda_l2=6.0,
                max_bin=95,
                feature_fraction=0.48,
                bagging_fraction=0.87,
                bagging_freq=3,
                feature_fraction_bynode=0.78,
                verbosity=-1,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                seed=seed,
            )
            tr = lgb.train(
                params, lgb.Dataset(x, label=y), num_boost_round=200 - (depth - 5) * 26
            )
            f = key + "_" + str(seed) + ".txt"
            tr.save_model(str(MODELS / f))
            trees.append(tr)
            names.append(f)
        save(
            dict(
                cfg=cfg,
                models=names,
                windows=len(y),
                recordings=len(n),
                pairs=len(obj.i),
            ),
            dest,
        )
        for p in [target] if target == "valid" else [target, "weak"]:
            z = score(p, cfg, trees)
            np.testing.assert_allclose(apply(p, key), z, atol=1e-6)
        print(key, len(obj.i), time.strftime("%T"), flush=True)


def variants(b):
    v = {k: [b + "_" + k] for k in MODES}
    v["mix"] = v["edge"] + v["gap"]
    return v


def verify():
    r = Record(ROOT)
    pairs = []
    for b, (p, _) in BRANCHES.items():
        add(r, p, b, variants(b))
        pairs.extend(
            (p, b + "_plain_single", b + "_" + k + "_single") for k in list(MODES)[1:]
        )
        pairs.append((p, b + "_baseline", b + "_mix"))
    r.finish()
    run(ROOT, pairs, "intervals63")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=[*BRANCHES, "proof", "record"])
    for b in ap.parse_args().steps:
        if b == "proof":
            proof()
        elif b == "record":
            verify()
        else:
            train(b)
            p = BRANCHES[b][0]
            describe(p, b, variants(b), *settings(p), dest=RES)
