"""Matched supervision-only and teacher-assisted students with the original streaming frontend."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from audio_data import transform
from mlx import core as mx
from mlx import nn
from nets import CNN, geometry, infer, schedule, setup

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from data import load
from metrics import choose

TRAIN = ["train", "room", "mix", "cats", "bg", "extra"]
ARCHS = ["fast", "light", "mid"]


def reduce(z):
    return 0.75 * z.max(-1) + 0.25 * z.mean(-1)


def multi_load(keys):
    return np.concatenate([np.load(k + "_edge.npy") for k in keys])


def dev():
    x = multi_load(["valid", "cal"])
    y = [load("valid", "time").max(1), load("cal", "tags")[:, 0].max(1)]
    return transform(x, "level"), y


def objective(z, ys):
    first, second = np.split(z, [len(ys[0])])
    a = choose(first, ys[0])
    b = choose(second, ys[1])
    q = lambda item: 0.4 * item["balanced"] + 0.35 * item["ap"] + 0.25 * item["best_f1"]
    return 0.6 * q(a) + 0.4 * q(b), a, b


def bce(z, y):
    return nn.losses.binary_cross_entropy(z, y, with_logits=True, reduction="mean")


def fit(arch, kd, groups, x, tt, logits, v, y, epochs=16, prefix=""):
    name = prefix + arch + ("_distilled" if kd else "_hard")
    seed = 414
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = CNN(arch, 1, "frame")
    bins = geometry(arch)[0]
    pieces = np.array_split(tt, bins, axis=1)
    target = np.column_stack(
        [tt.max(1)] + [0.55 * p.max(1) + 0.45 * p.mean(1) for p in pieces] + [logits]
    ).astype("f")

    def loss(net, x, t):
        z = net(x)
        s = reduce(z)
        frame = 0.8 * bce(z, t[:, 1:-1])
        if kd:
            return (
                0.65 * bce(s, t[:, 0])
                + frame
                + 1.55 * bce(s / 2.0, mx.sigmoid(t[:, -1] / 2.0))
            )
        return bce(s, t[:, 0]) + frame

    opt, step = setup(net, loss, 0.024)
    best = -1
    history = []
    tic = time.time()
    neg = groups["extra"]
    for ep in range(epochs):
        net.train()
        opt.learning_rate = schedule(ep, epochs)
        ix = np.column_stack(
            [
                rng.choice(groups[k], (134, n))
                for k, n in zip(TRAIN, [54, 40, 14, 6, 4, 10])
            ]
        )
        for ids in ix:
            a = x[ids]
            t = target[ids]
            if rng.random() < 0.45:
                a = a[:, ::-1, :].copy()
                t[:, 1:-1] = t[:, 1:-1][:, ::-1].copy()
            if rng.random() < 0.28:
                bg = x[rng.choice(neg, len(ids))] - rng.uniform(
                    0.5, 1.4, (len(ids), 1, 1)
                ).astype("f")
                a = np.maximum(a, bg)
            a += rng.uniform(-0.15, 0.15, (len(ids), 1, 1)).astype("f") * np.linspace(
                -1, 1, 64, dtype="f"
            )
            a += rng.normal(0, 0.055, (len(ids), 1, 1)).astype("f")
            if rng.random() < 0.45:
                j = int(rng.integers(56))
                a[:, :, j : j + int(rng.integers(2, 8))] = -0.25
            if rng.random() < 0.32:
                j = int(rng.integers(45))
                a[:, j : j + int(rng.integers(2, 5)), :] = -0.25
            step(np.clip(a, -1.0, 1.0), t)
        if ep % 2 == 0:
            continue
        z = reduce(infer(net, v))
        score, m1, m2 = objective(z, y)
        history.append({"epoch": ep + 1, "quality": score, "valid": m1, "cal": m2})
        if score > best:
            net.save_weights(str(ROOT / "models" / (name + ".npz")))
            best = score
        print(
            name,
            ep + 1,
            "valid/cal F1",
            round(m1["f1"], 4),
            round(m2["f1"], 4),
            "score",
            round(best, 4),
            "sec",
            round(time.time() - tic, 1),
            flush=True,
        )
    (ROOT / "results" / (name + ".json")).write_text(json.dumps(history, indent=2))


def main():
    d = np.load(ROOT / "results/teacher_train.npz")
    groups = {k: np.where(d["split"] == k)[0] for k in TRAIN}
    for k, g in groups.items():
        assert len(g) == len(load(k, "edge")) and np.all(
            d["row"][g] == np.arange(len(g))
        )
    z = np.clip(3.5 * (d["score"] - float(d["cutoff"])), -7, 7).astype("f")
    x = transform(multi_load(TRAIN), "level")
    v, y = dev()
    for arch in sys.argv[1:] or ARCHS:
        for kd in (False, True):
            fit(arch, kd, groups, x, d["time"], z, v, y)


if __name__ == "__main__":
    main()
