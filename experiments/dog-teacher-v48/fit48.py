"""Identical 10 s examples, targets and starting predictions across adaptation modes."""

import argparse
import json
import math
import time

import mlx.core as mx
import mlx.optimizers as opt
import numpy as np
from cache11 import CACHE
from clean14 import usable
from clock32 import mapping
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from net48 import MODES, forward, init, loss
from tap48 import MODELS, RES, SIZE, read

PARTS = {"b48": ["strong"], "w48": ["room"], "w48more": ["room", "animal", "extra"]}
RATES = {"backbone": 1.15e-5, "adapter": 0.00055, "head": 0.00057}


class Examples:
    def __init__(self, parts):
        self.inputs = []
        self.ids = []
        label = []
        weight = []
        for j, p in enumerate(parts):
            c = mapping(p, True)
            keep = usable(p)[c.files]
            h = read(p)
            self.inputs.append(h)
            self.ids.extend((j, i) for i in np.flatnonzero(keep))
            label.append(c.labels[keep])
            weight.append(
                np.column_stack([c.valid, c.owner])[keep] * c.weight[keep, None]
            )
        self.ids = np.asarray(self.ids)
        self.y = np.concatenate(label)
        self.w = np.concatenate(weight)
        if not (self.w.sum(1) > 0).all():
            raise ValueError("empty chunk")

    def batch(self, idx):
        x = np.empty((len(idx), SIZE), dtype="f2")
        for i, (src, r) in enumerate(self.ids[idx]):
            x[i] = self.inputs[src][r]
        return mx.array(x), mx.array(self.y[idx]), mx.array(self.w[idx])


def score(p, train, fixed, batch):
    a = read(p)
    mask = mapping(p).owner[:, ::2]
    values = []
    for i in range(0, len(a), batch):
        v = forward(train, fixed, mx.array(a[i : i + batch]))[1][:, ::2]
        values.append(np.array(v)[mask[i : i + batch]])
    z = np.concatenate(values)
    if not np.isfinite(z).all() or len(z) != len(boundaries(p)[0]):
        raise ValueError("grid")
    return z


def key(c):
    return c["branch"] + "_" + c["mode"]


def load_state(c):
    train, fixed = init(c["seed"], c["mode"])
    with np.load(MODELS / (key(c) + ".npz"), allow_pickle=False) as data:
        r = {
            k: {a: mx.array(data[k + "/" + a]) for a in part}
            for k, part in train.items()
        }
        if sum(map(len, r.values())) != len(data):
            raise ValueError("unexpected tensors")
    mx.eval(r)
    return r, fixed


def apply(p, name):
    c = json.loads((RES / (name + ".json")).read_text())["cfg"]
    if key(c) != name:
        raise ValueError(name)
    train, fixed = load_state(c)
    q = score(p, train, fixed, c["batch"])
    np.save(CACHE / p / (name + ".npy"), q)
    return q


def fit(c, data):
    name = key(c)
    path = RES / (name + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("configuration changed")
        return
    mx.random.seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    train, fixed = init(c["seed"], c["mode"])
    num = {k: sum(x.size for x in part.values()) for k, part in train.items() if part}
    stepper = {
        k: opt.AdamW(learning_rate=RATES[k], weight_decay=0.025, bias_correction=True)
        for k in num
    }

    def objective(t, x, y, w):
        return loss(t, fixed, x, y, w, c["mode"] == "edges")

    gradfn = mx.value_and_grad(objective)
    n = len(data.ids)
    batch = c["batch"]
    batches = math.ceil(n / batch)
    steps = batches * c["epochs"]
    warm = round(0.09 * steps)
    start = time.time()
    curves = []
    mean = None
    print(name, n, num, time.strftime("%T"), flush=True)
    for ep in range(c["epochs"]):
        order = rng.permutation(n)
        curve = []
        for m, i in enumerate(range(0, n, batch)):
            idx = order[i : i + batch]
            value, grad = gradfn(train, *data.batch(idx))
            g, norm = opt.clip_grad_norm(grad, 3.0)
            j = ep * batches + m
            r = min(1.0, (j + 1) / max(1, warm)) * (
                0.55 + 0.45 * math.cos(math.pi * max(0, j - warm) / (steps - warm))
            )
            for k, op in stepper.items():
                op.learning_rate = RATES[k] * r
                train[k] = op.apply_gradients(g[k], train[k])
            mx.eval(train, [o.state for o in stepper.values()], value, norm)
            curve.append(float(value.item()))
            if not np.isfinite(curve[-1] + norm.item()):
                raise ValueError("nonfinite update")
            if ep == 0 and m in (0, 8, 35, 90):
                print(
                    name,
                    "batch",
                    m,
                    round(curve[-1], 5),
                    round(time.time() - start, 2),
                    round(mx.get_peak_memory() / 1e9, 2),
                    time.strftime("%T"),
                    flush=True,
                )
        curves.append(float(np.mean(curve)))
        if ep >= c["epochs"] // 2:
            count = 1 + ep - c["epochs"] // 2
            mean = {
                k: {
                    a: (x if mean is None else mean[k][a] + (x - mean[k][a]) / count)
                    for a, x in part.items()
                }
                for k, part in train.items()
            }
            mx.eval(mean)
        print(
            name,
            "epoch",
            ep + 1,
            round(curves[-1], 5),
            round(time.time() - start, 1),
            time.strftime("%T"),
            flush=True,
        )
    p = c["dev"]
    raw = score(p, mean, fixed, batch)
    np.savez(
        MODELS / (name + ".npz"),
        **{
            k + "/" + a: np.array(x)
            for k, part in mean.items()
            for a, x in part.items()
        },
    )
    state, loaded = load_state(c)
    v = score(p, state, loaded, batch)
    err = float(np.max(np.abs(v - raw)))
    if err > 1e-4:
        raise ValueError("checkpoint")
    np.save(CACHE / p / (name + ".npy"), v)
    if p == "cal":
        np.save(CACHE / "weak" / (name + ".npy"), score("weak", state, loaded, batch))
    use = usable(p)[boundaries(p)[0]]
    diag = stats(v[use], truth(p)[use])
    display(name, diag)
    save(
        {
            "cfg": c,
            "trainable": num,
            "diagnostic": diag,
            "training_loss": curves,
            "max_score_reload_error": err,
        },
        path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=PARTS)
    parser.add_argument("modes", nargs="+", choices=MODES)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--seed", type=int, default=4801)
    a = parser.parse_args()
    mx.set_cache_limit(350 * 1024**2)
    parts = PARTS[a.branch]
    dev = "valid" if parts == ["strong"] else "cal"
    data = Examples(parts)
    for mode in a.modes:
        cfg = {
            "branch": a.branch,
            "parts": parts,
            "dev": dev,
            "mode": mode,
            "epochs": a.epochs,
            "seed": a.seed,
            "batch": a.batch,
        }
        fit(cfg, data)
        mx.clear_cache()
