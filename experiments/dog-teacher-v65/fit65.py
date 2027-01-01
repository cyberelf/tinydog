"""Fit a conditional model for the threshold using only out-of-fold training scores."""

import argparse
import time

import lightgbm as lgb
import numpy as np
from base55 import dev
from cache11 import CACHE
from check27 import settings
from compare21 import describe
from cuts65 import MODELS, RES, ROOT, Cuts, Loss
from grid55 import assemble, read
from learning import save
from record16 import Record
from record24 import add
from source55 import FAMILIES
from uncertainty19 import run

CASES = {
    "plain": ("compact", 0.6, 1.0, 0.0),
    "prior": ("compact", 0.6, 1.0, 0.47),
    "full": ("all", 0.6, 1.0, 0.47),
    "strict": ("all", 0.6, 1.6, 0.47),
    "broad": ("all", 0.6, 0.625, 0.47),
    "cold": ("all", 0.22, 1.0, 0.47),
    "smooth": ("all", 1.1, 1.0, 0.47),
}
BRANCHES = {"b65": "b55", "w65": "w55"}
SEEDS = (6503, 6511, 6521)


def fit(b):
    prior = BRANCHES[b]
    x, a, n, y, _, w = assemble(FAMILIES[prior], prior)
    c = Cuts(x, a, n)
    weight = np.add.reduceat(w, c.edges) / n
    info = dict(
        recordings=len(n), candidates=len(c.group), windows=len(y), settings=CASES
    )
    print(b, info["recordings"], info["candidates"], time.strftime("%T"), flush=True)
    for k, (field, temp, ratio, strength) in CASES.items():
        f = c.features[field].astype("f")
        obj = Loss(c, y, weight, temp, ratio)
        for j, seed in enumerate(SEEDS):
            # Keep each softmax complete. Automatic row sampling would not respect the groups.
            params = dict(
                objective=obj,
                metric="None",
                num_leaves=(7, 11, 15)[j],
                learning_rate=0.056,
                min_data_in_leaf=32,
                lambda_l2=3.0,
                max_bin=71,
                feature_fraction=0.8,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
                num_threads=2,
                seed=seed,
            )
            data = lgb.Dataset(f, label=obj.t, init_score=c.prior * strength)
            m = lgb.train(params, data, num_boost_round=108)
            m.save_model(str(MODELS / f"{b}_{k}_{seed}.txt"))
        print(b, k, time.strftime("%T"), flush=True)
    save(info, RES / (b + "_fit.json"))


def estimate(b, c):
    z = {"mean": c.raw, "energy": c.recover(0.55 * c.prior)}
    for k, (field, _, _, scale) in CASES.items():
        f = c.features[field].astype("f")
        values = []
        for seed in SEEDS:
            m = lgb.Booster(model_file=str(MODELS / f"{b}_{k}_{seed}.txt"))
            values.append(m.predict(f, raw_score=True, num_threads=2))
        q = c.recover(np.mean(values, axis=0) + scale * c.prior)
        cg = c.group[c.pos]
        assert not ((np.diff(q[c.order]) > 1e-6) & (np.diff(cg) == 0)).any()
        z[k] = q
    z["average"] = np.mean([z[k] for k in CASES], axis=0)
    return z


def apply(p, b):
    prior = BRANCHES[b]
    raw, a, n = read(p, prior)
    c = Cuts(raw, a, n)
    z = estimate(b, c)
    if p in dev(prior):
        np.testing.assert_allclose(
            z["mean"], np.load(CACHE / p / (prior + "_mean.npy")), atol=2e-6
        )
        # Select recordings of varying lengths and repeat independently, without any neighbours.
        ii = np.unique([0, len(a) // 2, len(a) - 1])
        idx = np.concatenate(
            [np.arange(c.edges[j], c.edges[j] + n[j]) for j in ii[::-1]]
        )
        small = estimate(b, Cuts(raw[idx], a[ii[::-1]], n[ii[::-1]]))
        for k in z:
            np.testing.assert_allclose(small[k], z[k][idx], atol=1.0e-6)
    for k, q in z.items():
        if not np.isfinite(q).all():
            raise ValueError("score")
        np.save(CACHE / p / (b + "_" + k + ".npy"), q.astype("f"))
    return z


def variants(b):
    return {k: [b + "_" + k] for k in ["mean", "energy", *CASES, "average"]}


def record():
    r = Record(ROOT)
    pairs = []
    for b, branch in BRANCHES.items():
        p = dev(branch)[0]
        add(r, p, b, variants(b))
        pairs.extend(
            (p, b + "_mean_single", b + "_" + k + "_single")
            for k in list(variants(b))[1:]
        )
        pairs.append((p, b + "_baseline", b + "_average"))
    r.finish()
    run(ROOT, pairs, "intervals65")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=[*BRANCHES, "record"])
    args = ap.parse_args()
    for b in args.steps:
        if b == "record":
            record()
        else:
            fit(b)
            parts = dev(BRANCHES[b])
            for p in parts:
                apply(p, b)
            describe(parts[0], b, variants(b), *settings(parts[0]), dest=RES)
