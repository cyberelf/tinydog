"""Apple Silicon MLX training. No audio or logits from the test split enter fitting."""

import json
import math
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from common import CANDIDATES, load, quality, score, specs


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        c = 1
        self.convs = []
        self.norms = []
        for op, k, s, out in specs(name):
            self.convs.append(
                nn.Conv2d(
                    c,
                    out,
                    k,
                    stride=s,
                    padding=k // 2 if s == 1 else 0,
                    groups=c if op == "d" else 1,
                    bias=False,
                )
            )
            self.norms.append(nn.BatchNorm(out, momentum=0.08))
            c = out
        self.head = nn.Linear(3 * c, 6)
        self.dropout = nn.Dropout(0.25 if name == "teacher" else 0.12)

    def __call__(self, x):
        for conv, bn in zip(self.convs, self.norms, strict=True):
            x = nn.relu(bn(conv(x)))
        return self.head(self.dropout(mx.mean(x, axis=1).reshape(x.shape[0], -1)))


def infer(m, x):
    m.eval()
    return np.concatenate(
        [
            np.array(m(mx.array(x[i : i + 256, ..., None])))
            for i in range(0, len(x), 256)
        ]
    )


def fit(name, d, fold=0, epochs=24, steps=36, seed=831):
    seed += fold
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    kd = name.endswith("_kd")
    m = Net(name)
    mx.eval(m.parameters())
    va = d["val"]
    tr = d["train"]
    x = d["x"]
    b = d["b"]
    y = d["y"]
    ids = [tr[b[tr] == k] for k in range(5)]
    pos = tr[(b[tr] < 0) & (y[tr] == 1)]
    neg = tr[(b[tr] < 0) & (y[tr] == 0)]
    teacher = np.zeros((len(x), 6), np.float32)
    if kd:
        t = Net("teacher")
        t.load_weights(f"teacher{fold}.npz")
        teacher[tr] = infer(t, x[tr])
    opt = optim.AdamW(learning_rate=0.003, weight_decay=0.008)

    def loss(model, x, labels, soft):
        z = model(x)
        # First 80 examples are breed-labelled, remaining 80 have time labels.
        lb = nn.losses.cross_entropy(
            z[:80, 1:], labels[:80], label_smoothing=0.04, reduction="mean"
        )
        ld = nn.losses.binary_cross_entropy(
            z[80:, 0],
            labels[80:].astype(mx.float32),
            with_logits=True,
            reduction="mean",
        )
        if kd:
            temp = 2.0
            kb = nn.losses.cross_entropy(
                z[:80, 1:] / temp,
                mx.softmax(soft[:80, 1:] / temp, axis=1),
                reduction="mean",
            )
            kdet = nn.losses.binary_cross_entropy(
                z[80:, 0] / temp,
                mx.sigmoid(soft[80:, 0] / temp),
                with_logits=True,
                reduction="mean",
            )
            lb = 0.6 * lb + 0.4 * temp**2 * kb
            ld = 0.6 * ld + 0.4 * temp**2 * kdet
        return lb + 1.4 * ld

    vg = nn.value_and_grad(m, loss)
    state = [m.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, labels, soft):
        v, g = vg(m, x, labels, soft)
        opt.update(m, g)
        return v

    best = -1
    tic = time.time()
    hist = []
    for ep in range(epochs):
        m.train()
        opt.learning_rate = (
            0.00018 + 0.0034 * (1 + math.cos(math.pi * ep / epochs)) * 0.5
        )
        for _ in range(steps):
            idx = np.concatenate(
                [rng.choice(a, 16) for a in ids]
                + [rng.choice(pos, 40), rng.choice(neg, 40)]
            )
            values = x[idx].copy()
            # Time offset, simulated microphone response, noise floor, short masks.
            values = np.roll(values, int(rng.integers(-9, 10)), axis=1)
            values += rng.uniform(-0.15, 0.15, (160, 1, 1)).astype("f") * np.linspace(
                -1, 1, 32, dtype="f"
            )
            if rng.random() < 0.75:
                src = x[rng.choice(neg, 80)] + rng.uniform(
                    -0.95, -0.30, (80, 1, 1)
                ).astype("f")
                values[:80] = np.maximum(values[:80], src)
            ft = int(rng.integers(0, 30))
            tm = int(rng.integers(0, 44))
            values[:, :, ft : ft + rng.integers(0, 4)] = -0.55
            values[:, tm : tm + rng.integers(0, 6), :] = -0.55
            labels = np.r_[b[idx[:80]], y[idx[80:]]].astype(np.int32)
            v = step(
                mx.array(np.clip(values, -1, 1)[..., None]),
                mx.array(labels),
                mx.array(teacher[idx]),
            )
            mx.eval(state, v)
        logits = infer(m, x[va])
        if not np.isfinite(logits).all() or not np.isfinite(v.item()):
            raise RuntimeError(f"nonfinite {name} {fold} {ep}")
        s = score(logits, b[va], y[va])
        hist.append(s)
        if fold == 7 or quality(s) > best:
            best = quality(s)
            m.save_weights(f"{name}{fold}.npz")
            best_ep = ep + 1
        if (ep + 1) % 4 == 0 or ep in (0, epochs - 1):
            print(
                f"{name}{fold} ep {ep + 1:2} loss {v.item():.3f} val F1={s['f1']:.3f} breed={s.get('top1', 0):.3f} macroR={s.get('balanced', 0):.3f} best_ep={best_ep} {time.time() - tic:.1f}s",
                flush=True,
            )
    return dict(epoch=best_ep, history=hist)


if __name__ == "__main__":
    fold = int(sys.argv[1])
    data = load(fold)
    for n in sys.argv[2:] or ["teacher"] + CANDIDATES:
        stats = fit(n, data, fold)
        with open(f"{n}{fold}.json", "w") as f:
            json.dump(stats, f)
