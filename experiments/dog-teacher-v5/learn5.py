"""Train on complete audio chunks, with targets only on the owned windows."""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import M, R, dump
from front5 import path
from metrics import choose, desc, report
from model5 import Model, dtype
from prep import metadata
from safetensors.torch import save_file
from targets import refs


def dense(d):
    n = len(d["paths"])
    a = d["frames"].reshape(-1, 50, 2).mean(2, dtype=np.float32)
    active = (a > 0).any(1)
    durations = a.mean(-1)
    y = np.zeros((n, 19), dtype="f")
    valid = np.zeros_like(y)
    short = np.zeros_like(y)
    frames = np.zeros((n, 500), dtype="f")
    keep = np.zeros_like(frames)
    row, slot = d["ix"][:, :2].T
    y[row, slot] = active
    valid[row, slot] = 1
    short[row, slot] = active & (durations <= 0.20)
    pos = slot[:, None] * 25 + np.arange(50)[None]
    frames[row[:, None], pos] = a
    keep[row[:, None], pos] = 1
    # Duplicate frame targets arise from overlapping windows of the same clip.
    assert np.array_equal(frames[row[:, None], pos], a)
    edge = (valid[:, 1:] * valid[:, :-1]) * np.abs(np.diff(y, axis=1))
    boundary = np.maximum(
        np.pad(edge, ((0, 0), (0, 1))), np.pad(edge, ((0, 0), (1, 0)))
    )
    return np.concatenate([y, valid, short, boundary, frames, keep], 1)


def read(enc, sets, cache=None):
    data = []
    tags = []
    groups = {}
    n = 0
    for s in sets:
        x = cache[s] if cache and s in cache else np.load(path(enc, s), mmap_mode="r")
        d = metadata(s)
        assert len(x) == len(d["paths"])
        t = dense(d)
        g = groups[s] = np.arange(n, n + len(x))
        groups[s + "_pos"] = g[t[:, :19].sum(1) > 0]
        groups[s + "_edge"] = g[t[:, 38:76].sum(1) > 0]
        data.append(x)
        tags.append(t)
        n += len(x)
    return (
        torch.from_numpy(np.concatenate(data)),
        torch.from_numpy(np.concatenate(tags)),
        groups,
    )


def load_valid(enc):
    x = torch.from_numpy(np.load(path(enc, "valid")))
    return x, metadata("valid")["ix"], refs("valid")[:2]


def sample(groups, rng, style):
    if style == "home":
        numbers = {
            "train": 6,
            "train_edge": 1,
            "room": 3,
            "room_pos": 2,
            "mix": 2,
            "cats": 1,
            "extra": 1,
        }
    elif style == "clean":
        numbers = {"train": 14, "train_edge": 2}
    else:
        numbers = {
            "train": 10,
            "train_edge": 2,
            "room": 1,
            "room_pos": 1,
            "mix": 1,
            "cats": 1,
        }
    return rng.permutation(
        np.concatenate([rng.choice(groups[k], v) for k, v in numbers.items()])
    )


def losses(outputs, t, paired):
    score, logits, region = outputs
    y, valid, short, edge, frames, keep = t.split([19, 19, 19, 19, 500, 500], dim=1)

    def bce(x, y):
        return F.binary_cross_entropy_with_logits(x, y, reduction="none")

    def average(x, w):
        return (x * w).sum() / w.sum().clamp_min(1.0)

    weight = valid
    if paired:
        # Raise the weight on misses of brief calls, context-only negatives and other hard negatives.
        hard = score.detach().sigmoid() * (1 - y)
        weight = valid * (1 + 0.75 * short + 0.55 * edge * (1 - y) + 0.80 * hard)
    total = average(bce(score, y) + 0.16 * bce(region, y), weight) + 0.65 * average(
        bce(logits, frames), keep
    )
    if paired:
        dy = y[:, 1:] - y[:, :-1]
        gap = (score[:, 1:] - score[:, :-1]) * dy
        total = total + 0.20 * average(
            F.softplus(1.1 - gap), dy.abs() * valid[:, 1:] * valid[:, :-1]
        )
    return total


@torch.inference_mode()
def predict(net, x, ix, device):
    net.eval()
    pred = []
    for i in range(0, len(x), 24):
        pred.append(net(x[i : i + 24].to(device, dtype=dtype(device)))[0].cpu().numpy())
    z = np.concatenate(pred)[ix[:, 0], ix[:, 1]]
    assert np.isfinite(z).all()
    return z


def quality(z, y, d):
    m = choose(z, y)
    t = m["threshold"]
    m["short"] = float((z[y & (d <= 0.1)] >= t).mean())
    m["brief"] = float((z[y & (d <= 0.5)] >= t).mean())
    m["stable"] = float(
        np.mean(
            [
                min(v["precision"], v["recall"])
                for v in [
                    report(z, y, t + s * z.std()) for s in (-0.08, -0.04, 0.04, 0.08)
                ]
            ]
        )
    )
    m["quality"] = (
        0.48 * m["balanced"]
        + 0.22 * m["stable"]
        + 0.17 * m["ap"]
        + 0.08 * m["f1"]
        + 0.05 * m["brief"]
    )
    return m


def fit(enc, style, train, dev, device, epochs=7, steps=100):
    tuned = style not in ("fixed", "plain")
    paired = style != "plain"
    seed = (
        314 if style in ("fixed", "plain", "tune") else 576 if style == "clean" else 955
    )
    name = enc + "_" + style
    x, t, groups = train
    vx, ix, (vy, d) = dev
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(enc, tuned).to(device)
    lv = 0.000045 if style != "home" else 0.000027
    params = [{"params": model.head.parameters(), "lr": 0.002}]
    if tuned:
        params.append({"params": model.last.parameters(), "lr": lv})
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[p["lr"] for p in params],
        pct_start=0.15,
        div_factor=10,
        final_div_factor=6,
        total_steps=epochs * steps,
    )
    trainable = [a for a in model.parameters() if a.requires_grad]
    print(
        "fit", name, sum(p.numel() for p in trainable), time.strftime("%T"), flush=True
    )
    start = time.time()
    best = -1
    history = []
    for e in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        for step in range(steps):
            ids = sample(groups, rng, style)
            data = x[ids].to(device, dtype=dtype(device))
            target = t[ids].to(device)
            opt.zero_grad(set_to_none=True)
            loss = losses(model(data), target, paired)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.5)
            opt.step()
            scheduler.step()
            total += loss.detach()
            if e == 0 and step in (0, 24):
                print(
                    name,
                    "step",
                    step,
                    float(total) / (step + 1),
                    round(time.time() - start, 1),
                    flush=True,
                )
        z = predict(model, vx, ix, device)
        m = quality(z, vy, d)
        history.append(dict(epoch=e + 1, loss=float(total) / steps, **m))
        if m["quality"] > best:
            best = m["quality"]
            save_file(model.export(), str(M / (name + ".safetensors")))
            np.save(name + "_dev.npy", z)
        dump(R / (name + "_history.json"), history)
        print(
            name,
            e + 1,
            desc(m),
            "short",
            round(m["short"], 3),
            "loss",
            round(float(total) / steps, 4),
            "sec",
            round(time.time() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("encoder", choices=["atst", "passt"])
    p.add_argument(
        "styles", nargs="+", choices=["fixed", "plain", "tune", "home", "clean"]
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    torch.set_num_threads(4)
    sets = ["train"]
    if any(k != "clean" for k in a.styles):
        sets += ["room", "mix", "cats"]
    if "home" in a.styles:
        sets += ["extra"]
    dev = load_valid(a.encoder)
    train = read(a.encoder, sets)
    for s in a.styles:
        fit(a.encoder, s, train, dev, a.device, a.epochs, a.steps)
