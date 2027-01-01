"""Score with a sliding history of fixed acoustic summaries, never crossing recording boundaries."""

import json
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from prepare import DEV, TRAIN
from prepare import WORK as ROOT


def measures(z, y):
    y = y.astype(bool)
    n = int(y.sum())
    order = np.argsort(-z)
    ok = np.r_[z[order][1:] != z[order][:-1], True]
    tp = np.cumsum(y[order])
    pred = np.arange(1, len(y) + 1)
    pr = tp / pred
    re = tp / n
    f = 2 * tp / (pred + n)
    metric = 0.65 * np.minimum(pr, re) + 0.35 * f
    i = int(np.where(ok, metric, -1).argmax())
    return {
        "score": float(metric[i]),
        "cut": float(z[order[i]]),
        "precision": float(pr[i]),
        "recall": float(re[i]),
        "f1": float(f[i]),
        "tp": int(tp[i]),
        "fp": int(pred[i] - tp[i]),
        "fn": int(n - tp[i]),
    }


def data(p, tap):
    path = ROOT / f"{p}_mean{tap}.npy"
    d = np.load(ROOT / f"{p}_labels.npz")
    return np.load(path), d["y"], d["ids"]


def history(ids, past, future=0):
    t = np.arange(len(ids))[:, None] + np.arange(-past, future + 1)[None, :]
    t = np.where((t >= 0) & (t < len(ids)), t, np.arange(len(ids))[:, None])
    return np.where(ids[t] == ids[:, None], t, np.arange(len(ids))[:, None]).astype("i")


class Temporal(nn.Module):
    def __init__(self, channels, hidden, steps, past, future):
        super().__init__()
        self.past = past
        self.future = future
        self.project = nn.Linear(channels, hidden, bias=False)
        self.scale = nn.BatchNorm(hidden, eps=1.0e-4, momentum=0.04)
        self.read = nn.Linear((steps + past + future) * hidden, 96, bias=False)
        self.post = nn.BatchNorm(96, eps=1.0e-4, momentum=0.04)
        self.head = nn.Linear(96, 7)
        self.drop = nn.Dropout(0.32)

    def __call__(self, x):
        h = nn.relu(self.scale(self.project(x)))
        z = mx.concatenate(
            [
                h[:, self.past],
                h[:, : self.past].mean(2),
                *([h[:, self.past + 1 :].mean(2)] if self.future else []),
            ],
            axis=1,
        )
        z = self.drop(z).reshape(z.shape[0], -1)
        return self.head(self.drop(nn.relu(self.post(self.read(z)))))


def score(z):
    return 0.70 * z[:, 0] + 0.30 * (0.75 * z[:, 1:].max(1) + 0.25 * z[:, 1:].mean(1))


def predict(net, x, ids):
    net.eval()
    m = history(ids, net.past, net.future)
    xx = mx.array(x)
    return np.concatenate(
        [
            np.asarray(net(xx[mx.array(j)].astype(mx.float32)))
            for j in np.array_split(m, max(1, len(m) // 300))
        ]
    )


def weak_data(tap):
    x, y, ids = data("weak", tap)
    return x, weak_targets(y, ids), ids


def weak_targets(y, ids):
    import os

    cache = Path(os.environ["C"]) / "weak"
    sup = json.loads((cache / "supervision.json").read_text())
    lengths = np.array(
        [
            z[1] // 8000 - 1
            for z in json.loads((cache / "manifest.json").read_text())["files"]
        ]
    )
    use = np.isin(np.repeat(np.arange(len(sup)), lengths), ids)
    assert np.array_equal(np.repeat(np.arange(len(sup)), lengths)[use], ids)
    teacher = np.mean(
        [
            np.load(cache / (k + ".npy"))[use]
            for k in ["w14_all", "w14_aux", "w14_near"]
        ],
        axis=0,
    )
    clip = np.array(["Dog" in rec["weak"] for rec in sup])[ids]
    y[:, :] = -1
    y[:, 0] = clip / (1 + np.exp(-1.7 * (teacher - 0.15)))
    return y


def train(
    tap,
    n_epoch=12,
    hidden=64,
    seed=11503,
    past=5,
    future=0,
    weak=False,
    expert="joint",
    suffix="",
    shift=False,
    hard=False,
):
    run = (
        f"ctx{tap}p{past}f{future}"
        + ("w" if weak else "")
        + (expert if expert != "joint" else "")
        + suffix
        + ("a" if shift else "")
    )
    start = time.time()
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    parts = {"joint": TRAIN, "dog": ["strong"], "home": ["room"]}[expert]
    sources = [data(p, tap) for p in parts]
    if shift:
        sources.extend(data(p + "4000", tap) for p in parts)
    if weak:
        sources.append(weak_data(tap))
    if hard:
        from challenge import weights

        assert weak and expert in ("joint", "home")
        names = list(parts) + ([s + "4000" for s in parts] if shift else []) + ["weak"]
        sources = [
            (xx, np.column_stack([yy, weights(p, yy, ii)]), ii)
            for p, (xx, yy, ii) in zip(names, sources, strict=True)
        ]
    x, y, ids = zip(*sources)
    idx = np.concatenate(
        [
            history(u, past, future) + a
            for a, u in zip(np.cumsum([0] + [len(u) for u in ids[:-1]]), ids)
        ]
    )
    ev = {p: data(p, tap) for p in DEV}
    model = Temporal(x[0].shape[-1], hidden, x[0].shape[1], past, future)
    x = mx.array(np.vstack(x))
    y = mx.array(np.vstack(y))
    m = mx.array(idx)
    opt = optim.AdamW(learning_rate=0.001, weight_decay=0.04)
    mx.eval(model.parameters(), x, y, m)

    def objective(net, b, t):
        mask = mx.random.bernoulli(0.8, (b.shape[0], 1, 1, b.shape[-1])).astype(b.dtype)
        out = net((b * mask / 0.8).astype(mx.float32))
        bce = nn.losses.binary_cross_entropy
        if weak:
            valid = t[:, 1] >= 0
            weight = mx.where(valid, 1.0, 0.57)
            ce = bce(score(out), t[:, 0], reduction="none")
            aux = bce(out[:, 1:], mx.maximum(t[:, 1:7], 0.0), reduction="none").mean(1)
            loss = weight * ce + 0.56 * aux * valid
            return (loss * t[:, 7] if hard else loss).mean()
        return bce(score(out), t[:, 0]) + 0.56 * bce(out[:, 1:], t[:, 1:])

    vg = nn.value_and_grad(model, objective)
    states = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=states, outputs=states)
    def step(b, t):
        loss, g = vg(model, b, t)
        opt.update(model, g)
        return loss

    best = -1
    trace = []
    for ep in range(n_epoch):
        model.train()
        opt.learning_rate = 0.00135 * (1.06 + np.cos(np.pi * ep / n_epoch))
        bs = 192
        rows = rng.permutation(len(x))
        total = 0.0
        for j, ii in enumerate(rows[: len(rows) // bs * bs].reshape(-1, bs)):
            k = mx.array(ii.astype("i"))
            los = step(x[m[k]], y[k])
            mx.eval(los, states)
            total += los.item()
        res = {}
        preds = {}
        for p, (xx, yy, id0) in ev.items():
            preds[p] = predict(model, xx, id0)
            res[p] = measures(score(preds[p]), yy[:, 0])
        a, b = [res[p]["score"] for p in DEV]
        overall = {"joint": 0.65 * (a + b) / 2 + 0.35 * min(a, b), "dog": a, "home": b}[
            expert
        ]
        trace.append(dict(epoch=ep + 1, score=overall, loss=total / (j + 1), **res))
        print(
            run,
            ep + 1,
            "%.1fs" % (time.time() - start),
            "%.4f" % (total / (j + 1)),
            *(
                f"{p} "
                + ",".join("%.2f" % (100 * r[k]) for k in ("precision", "recall", "f1"))
                + "@{:.2f}".format(r["cut"])
                for p, r in res.items()
            ),
            "*" if overall > best else "",
            flush=True,
        )
        if overall > best:
            best = overall
            model.save_weights(str(ROOT / (run + ".npz")))
            np.savez(ROOT / (run + "_scores.npz"), **preds)
        (ROOT / (run + ".json")).write_text(
            json.dumps(
                {
                    "tap": tap,
                    "hidden": hidden,
                    "seed": seed,
                    "past": past,
                    "future": future,
                    "weak": weak,
                    "expert": expert,
                    "shift": shift,
                    "trace": trace,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    for tap, past, expert, shift in [
        (10, 10, "joint", True),
        (7, 8, "joint", True),
        (10, 10, "dog", False),
        (10, 10, "home", False),
    ]:
        train(
            tap,
            past=past,
            weak=expert != "dog",
            expert=expert,
            shift=shift,
            suffix="r",
            n_epoch=12,
        )
