"""Warm start the same 64 KiB profile, measuring teacher and mining effects separately."""

import argparse
import json
import time
from functools import partial

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from context import measures, score
from design4 import EPOCHS, PARTS, RECIPES, SEED, STEPS
from layout3 import DEEP, PAST
from mlx import nn
from prepare import DEV
from prepare import WORK as T
from score90 import counts, pair_select
from targets4 import baseline, logits3
from train3 import build


def targets(parts):
    """Fit normalization on the same training recordings as the student."""
    xs, zs = [], []
    for p in parts:
        assert p in PARTS
        with np.load(T / f"{p}_v2.npz") as a:
            xs.append(a["h"])
            zs.append(a["z"])
    h = np.concatenate(xs)
    mu = h.mean((0, 1), dtype="d").astype("f")
    std = h.std((0, 1), dtype="d").astype("f").clip(0.03)
    normal = ((h - mu) / std).clip(-4, 4)
    return mx.array(normal), mx.array(np.concatenate(zs).clip(-9, 9))


def assess(net, dev):
    data = {}
    metrics = {}
    for p, (x, y, ix, _) in dev.items():
        z = score(logits3(net, x, ix))
        true = np.asarray(y)[:, 0].astype(bool)
        metrics[p] = measures(z, true)
        data[p] = (true, z)
    cut, _ = pair_select(data)
    common = {p: counts(y, z >= cut) for p, (y, z) in data.items()}
    # Retain separate-domain quality as well as the common operating point.
    v, c = (metrics[p]["score"] for p in DEV)
    mean = sum(m["f1"] for m in common.values()) / 2
    q = 0.5 * mean + 0.5 * (0.65 * (v + c) / 2 + 0.35 * min(v, c))
    return dict(score=q, common=common, cut=cut, **metrics)


def noisy_inputs(x):
    """Reuse the original offsets and labels, swapping only Barkopedia audio."""
    pos = 0
    pieces = []
    for p in PARTS:
        ids = np.load(T / f"{p}_labels.npz")["ids"]
        n = len(ids) + len(np.unique(ids))
        if p in ("strong", "strong4000"):
            a = np.load(T / f"{p}_overlay.npy")
            assert a.shape == (n, 48, 64, 2) and a.dtype == np.int8
            pieces.append(mx.array(a))
        else:
            pieces.append(x[pos : pos + n])
        pos += n
    assert pos == len(x)
    return mx.concatenate(pieces)


def train(name, data, dev, v2, hard, epochs=EPOCHS, steps=STEPS, seed=SEED):
    kd, mult, soft = RECIPES[name]
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    x, y, ix, t = data
    if name == "roomonly":
        hard = hard * (y[:, 1] >= 0)
    noisy = noisy_inputs(x) if name == "overlay" else None
    net = baseline()
    net.alignment = nn.Linear(32, 64)
    opt = optim.AdamW(learning_rate=0.0012, weight_decay=0.035)
    mx.eval(net.parameters(), x, y, t, hard, *v2)

    def loss(net, raw, inds, target, teach, mask4, v2h, v2z):
        a = raw.astype(mx.float32) / 16
        f = mx.arange(64)[None, None, :, None]
        u = mx.random.uniform(shape=(len(raw), 1, 1, 4))
        mask = mx.abs(f - 74 * u[..., 0:1] + 5) > u[..., 1:2] * 3.4
        a = (
            a * (0.77 + u[..., 2:3] * 0.46)
            + (f / 64 - 0.5) * (u[..., 3:4] - 0.5) * 1.25
        ) * mask
        h = net.encode(a)
        z, v = net.classify(h, inds)
        valid = target[:, 1] >= 0
        bce = nn.losses.binary_cross_entropy
        main = bce(score(z), target[:, 0], reduction="none")
        sub = bce(z[:, 1:], mx.maximum(target[:, 1:7], 0.0), reduction="none").mean(1)
        weights = 1.0 + (mult - 1.0) * mask4
        supervised = main * mx.where(valid, 1.0, 0.57) + 0.56 * sub * valid
        total = (weights * supervised).sum() / weights.sum() + 0.14 * (
            (v - teach) ** 2
        ).mean()
        if kd:
            cur = h[inds[:, -1]].reshape(len(inds), 6, net.hidden)
            total = total + kd * ((net.alignment(cur) - v2h) ** 2).mean()
        if soft:
            # T=2, train on the teacher's binary main and six region logits.
            teacher = mx.sigmoid(v2z / 2)
            term = bce(z / 2, teacher, reduction="none")
            total = (
                total + 4 * soft * (0.5 * term[:, 0] + 0.5 * term[:, 1:].mean(1)).mean()
            )
        return total

    vg = nn.value_and_grad(net, loss)
    state = [net.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*args):
        l, g = vg(net, *args)
        opt.update(net, g)
        return l

    start = time.monotonic()
    best = -1
    trace = []
    for ep in range(epochs):
        net.train()
        # On alternating epochs align noisy student features with the clean teacher.
        source = noisy if noisy is not None and ep % 2 == 0 else x
        opt.learning_rate = 0.00065 * (1.06 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(len(ix) // 16)[: steps * 16].reshape(-1, 16)
        tot = 0
        for rows in order:
            sample = (rows[:, None] * 16 + np.arange(16)).ravel()
            a = ix[sample]
            need, inv = np.unique(a, return_inverse=True)
            take = mx.array(np.pad(need, (0, (-len(need)) % 64), mode="wrap"))
            loc = mx.array(inv.reshape(a.shape).astype("i"))
            i = mx.array(sample.astype("i"))
            l = step(source[take], loc, y[i], t[i], hard[i], v2[0][i], v2[1][i])
            mx.eval(l, state)
            tot += l.item()
        rec = dict(epoch=ep + 1, loss=tot / len(order), **assess(net, dev))
        trace.append(rec)
        q = rec["score"]
        print(
            name,
            ep + 1,
            round(time.monotonic() - start, 1),
            *(f"{p} {rec['common'][p]['f1'] * 100:.2f}" for p in DEV),
            round(q, 5),
            "*" if q > best else "",
            flush=True,
        )
        if q > best:
            best = q
            net.save_weights(str(T / (name + ".npz")))
        cfg = {
            "budget": 64,
            "widths": DEEP[64],
            "hidden": 32,
            "past": PAST,
            "future": 0,
            "seed": seed,
            "epochs": epochs,
            "steps": steps,
            "base": "V3/k64",
            "v98": 0.14,
            "feature": kd,
            "multiplier": mult,
            "soft": soft,
            "trace": trace,
        }
        (T / (name + ".json")).write_text(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="+", choices=RECIPES)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if (T / "frozen.json").exists():
        raise FileExistsError("Use another workspace for repeats")
    data = build(PARTS, PAST)
    assert len(data[1]) == 79594
    dev = {p: build([p], PAST) for p in DEV}
    hard = mx.array(
        np.concatenate([np.load(T / f"{p}_hard.npy") for p in PARTS]).astype("f")
    )
    v2 = targets(PARTS) if any(RECIPES[n][0] for n in args.names) else (hard, hard)
    for name in args.names:
        train(name, data, dev, v2, hard, seed=args.seed)


if __name__ == "__main__":
    main()
