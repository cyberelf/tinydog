"""Fit new heads using only training rows. Validation sources are evaluated separately."""

import gc
import sys
import time

import mlx.core as mx
import numpy as np
from mlx import nn

from conv import aggregate, schedule, setup
from data import load, write
from metrics import choose
from prior import index_neighbours
from third import (
    FIT,
    RUNS,
    Multi,
    neighbourhood,
    padded,
    paths,
    pooled,
    run,
    std,
    wide_input,
)


def truth(key):
    if key == "bg":
        return np.zeros((len(paths(key)), 3, 100), "f")
    if key in ("train", "valid"):
        y = load(key, "time")
        return np.pad(y[:, None, :], ((0, 0), (0, 2), (0, 0))).astype("f")
    return load(key, "tags").astype("f")


def targets(y, bins):
    seq = np.split(y, np.rint(np.linspace(0, 100, bins + 1)[1:-1]).astype(int), axis=2)
    t = np.stack(
        [y.max(-1)] + [0.5 * a.mean(-1) + 0.5 * a.max(-1) for a in seq], axis=2
    )
    return t.astype("f")


def loss_fn(aux):
    def loss(m, x, t):
        z = m(x)
        labels = t[:, :, 1:]
        weights = t[:, :, 0]
        bce = nn.losses.binary_cross_entropy
        frame = bce(z, labels[:, :, 1:], with_logits=True, reduction="none").mean(-1)
        event = bce(aggregate(z), labels[:, :, 0], with_logits=True, reduction="none")
        terms = (event + 0.85 * frame) * weights
        return (terms[:, 0] + aux * (terms[:, 1] + terms[:, 2])).mean()

    return loss


def part_quality(stats):
    return (
        0.30 * stats["balanced"]
        + 0.30 * stats["ap"]
        + 0.20 * stats["best_f1"]
        + 0.10 * stats["p_at_r90"]
        + 0.10 * stats["r_at_p90"]
    )


class Samples:
    def __init__(self, field, home_only):
        self.places = {}
        self.grid = []
        self.mask = []
        self.v = {}
        rows = []
        info = []
        total = 0
        for k in (
            ["room", "mix", "cats", "bg"]
            if home_only
            else ["room", "mix", "cats", "bg", "train", "extra"]
        ):
            y = truth(k)
            a = std(k, field)
            assert len(a) == len(y)
            ix = index_neighbours(paths(k))
            ix[ix >= 0] += total
            weights = np.ones((len(y), 3), "f")
            if k in ("train", "bg"):
                weights[:, 1:] = 0
            if k == "mix":
                weights[:, 1] = 0
            rows.append(a)
            info.append(y)
            self.grid.append(ix)
            self.mask.append(weights)
            self.places[k] = np.arange(total, total + len(y))
            if k == "room":
                dogs = y[:, 0].max(1) == 1
                self.places["positive"] = np.where(dogs)[0] + total
            total += len(y)
        self.x = np.concatenate(rows + [np.zeros_like(rows[0][:1])])
        del rows
        self.t = np.concatenate(info)
        self.mask = np.concatenate(self.mask)
        self.grid = np.concatenate(self.grid)
        for k in ["cal"] if home_only else ["valid", "cal"]:
            self.v[k] = (
                padded(std(k, field)),
                index_neighbours(paths(k)),
                truth(k)[:, 0].max(1),
            )
        print("Loaded", field, total, flush=True)


def fit(name, data, epochs=7):
    mode, steps, seed, aux, policy, bonus = RUNS[name]
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    y = targets(data.t, steps * 6)
    weights = data.mask.copy()
    weights[data.places["positive"], 0] *= bonus
    u = np.concatenate([weights[:, :, None], y], 2)
    proportions = {
        "base": {"train": 46, "room": 46, "positive": 10, "bg": 10},
        "mix": {"train": 38, "room": 38, "positive": 10, "mix": 14, "cats": 6, "bg": 6},
        "real": {
            "train": 28,
            "room": 36,
            "positive": 10,
            "mix": 12,
            "cats": 6,
            "bg": 4,
            "extra": 16,
        },
        "home": {"room": 76, "positive": 12, "mix": 12, "cats": 6, "bg": 6},
    }[policy]
    if mode == "wide":
        broad = neighbourhood(data.grid)
        pool = pooled(data.x)
    m = Multi(name)
    opt, step = setup(m, loss_fn(aux), 0.035)
    tic = time.time()
    best = -1
    history = []
    for ep in range(epochs):
        m.train()
        opt.learning_rate = schedule(ep, epochs, 0.00155)
        ix = np.column_stack(
            [rng.choice(data.places[k], (155, n)) for k, n in proportions.items()]
        )
        for ids in ix:
            if mode == "wide":
                x = wide_input(data.x, pool, broad[ids])
            else:
                x = data.x[data.grid[ids] if mode == "context" else ids]
            t = u[ids]
            if rng.random() < 0.45:
                if mode == "wide":
                    x = np.concatenate([x[:, :18][:, ::-1], x[:, 18:][:, ::-1]], axis=1)
                else:
                    x = x[:, ::-1, ::-1] if mode == "context" else x[:, ::-1]
                t[:, :, 2:] = t[:, :, 2:][:, :, ::-1].copy()
            step(x, t)
        scores = {}
        values = {}
        for k, (v, grid, vy) in data.v.items():
            z = run(m, v, grid if mode in ("context", "wide") else grid[:, 1])[:, 0]
            scores[k] = choose(z, vy)
            values[k] = z
        objective = np.mean([part_quality(a) for a in scores.values()]).item()
        history.append(dict(epoch=ep + 1, score=objective, **scores))
        if objective > best:
            best = objective
            m.save_weights(str(FIT / (name + ".safetensors")))
            np.savez("dev_" + name + ".npz", **values)
        print(
            name,
            ep + 1,
            " ".join(
                k
                + " F1={:.4f} AP={:.4f} P@90R={:.4f}".format(
                    r["f1"], r["ap"], r["p_at_r90"]
                )
                for k, r in scores.items()
            ),
            "best",
            round(best, 4),
            "sec",
            round(time.time() - tic, 1),
            flush=True,
        )
        write(name + "_history.json", history)
    del m
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    jobs = sys.argv[1:] or list(RUNS)
    for group in ["home", "beats", "long"]:
        chosen = [
            k
            for k in jobs
            if ("home" if k == "home" else "long" if RUNS[k][0] == "long" else "beats")
            == group
        ]
        if not chosen:
            continue
        d = Samples("long" if group == "long" else "beats", group == "home")
        for k in chosen:
            fit(k, d)
        del d
        gc.collect()
