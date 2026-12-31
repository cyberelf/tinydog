"""Train new timing heads on V4 features, using train, room and every extra negative."""

import argparse
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from audio4 import SR, M, R, dump
from decoder import Decoder, aligned_side
from metrics import choose, desc
from prep import anno, coverage, metadata
from safetensors.torch import save_file
from torch.nn import functional as F

TRAIN = ("train", "room", "extra")
DEV = ("valid", "cal")


def reference(part):
    if part not in DEV + TRAIN:
        raise ValueError(part)
    d = metadata(part)
    if part == "valid":
        lab = anno(part)
        return np.stack(
            [coverage(lab[Path(d["paths"][r]).name], t / SR)[1] for r, s, t in d["ix"]]
        )
    return d["frames"]


@lru_cache
def auxiliary():
    return [anno("room", (k,)) for k in ("Cat", "Speech")]


def targets(part):
    d = metadata(part)
    f = reference(part)
    n = len(d["paths"])
    row, s, _t = d["ix"].T
    y = np.zeros((n, 500, 5), "f")
    pos = 25 * s[:, None] + np.arange(50)
    tag = f.reshape(-1, 50, 2).mean(2)
    y[row[:, None], pos, 0] = tag
    y[row[:, None], pos, 3] = 1
    assert np.array_equal(y[row[:, None], pos, 0], tag)
    if part in ("room", "extra"):
        y[:, :, 4] = 1
        for label, events in enumerate(auxiliary(), 1):
            for i, path in enumerate(d["paths"]):
                for a, b in events[path]:
                    y[
                        i, max(0, int(a * 50)) : min(500, int(np.ceil(b * 50))), label
                    ] = 1
    return y


def loss(pred, z):
    score, half, dense = pred

    def bce(x, t):
        return F.binary_cross_entropy_with_logits(x, t, reduction="none")

    def mean(v, m):
        return (v * m).sum() / m.sum().clamp_min(1.0)

    t = z[:, :, 0].reshape(-1, 20, 25)
    k = z[:, :, 3].reshape(-1, 20, 25)
    pos = (t.amax(-1) > 0).float()
    valid = k.amin(-1)
    y = torch.maximum(pos[:, :-1], pos[:, 1:])
    mask = valid[:, :-1] * valid[:, 1:]
    brief = (t.sum(-1)[:, :-1] + t.sum(-1)[:, 1:] <= 6).float() * y
    gap = y[:, 1:] - y[:, :-1]
    rank = mean(
        F.softplus(1.2 - gap * (score[:, 1:] - score[:, :-1])),
        gap.abs() * mask[:, 1:] * mask[:, :-1],
    )
    hard = (score.detach().sigmoid() - y).abs()
    w = mask * (1 + 0.6 * brief + 0.75 * hard)
    return (
        mean(bce(score, y), w)
        + 0.42 * mean(bce(half, pos), valid)
        + 0.60 * mean(bce(dense[:, :, 0], z[:, :, 0]), z[:, :, 3])
        + 0.25
        * mean(bce(dense[:, :, 1:], z[:, :, 1:3]).sum(-1), z[:, :, 3] * z[:, :, 4])
        + 0.20 * rank
    )


def stack(parts, name, special=False):
    if special:
        return np.concatenate(
            [
                aligned_side(np.load(f"atst_raw_{p}.npz")["atst"]).astype("f2")
                for p in parts
            ]
        )
    data = [np.load(f"general_{name}_{p}.npy", mmap_mode="r") for p in parts]
    return np.concatenate(data)


@torch.inference_mode()
def predict(net, x, s, device):
    net.eval()
    return np.concatenate(
        [
            net(
                x[j : j + 48].to(device),
                s[j : j + 48].to(device) if s is not None else None,
            )[0]
            .cpu()
            .numpy()
            for j in range(0, len(x), 48)
        ]
    )


def fit(name, special, dev, seed, epochs, batches, X, S, Z, devset):
    code = name + ("_special" if special else "_general") + str(seed)
    print("fit", code, time.strftime("%T"), flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Decoder(special)
    sub = X[::10, ::6].float().reshape(-1, 788)
    net.mu.copy_(sub.mean(0))
    net.scale.copy_(sub.std(0).clamp_min(0.01).reciprocal())
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0017, total_steps=batches * epochs, pct_start=0.17
    )
    z = torch.from_numpy(Z)
    # Balanced batches contain ordinary backgrounds, speech, cats and true positives.
    n1, _n2 = [len(metadata(p)["paths"]) for p in TRAIN[:2]]
    part = np.arange(len(X))
    pos = Z[:, :, 0].max(1) > 0
    cat = Z[:, :, 1].max(1) > 0
    pools = [
        part[part < n1],
        part[(part >= n1) & pos],
        part[(part >= n1) & (~pos)],
        part[cat],
    ]
    best = -1
    hist = []
    for e in range(1, epochs + 1):
        net.train()
        for j in range(batches):
            if j == 0 or j % 40 == 0:
                print(code, e, j, time.strftime("%T"), flush=True)
            idx = np.concatenate(
                [rng.choice(pool, k) for pool, k in zip(pools, [13, 7, 9, 3])]
            )
            x = X[idx].to(dev)
            t = z[idx].to(dev)
            side = S[idx].to(dev) if special else None
            opt.zero_grad(set_to_none=True)
            a = loss(net(x, side), t)
            a.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        log = {"epoch": e, "loss": float(a.detach().cpu())}
        for k, (u, v, r, s, y) in devset.items():
            q = predict(net, u, v if special else None, dev)[r, s]
            log[k] = choose(q, y)
        b, c = (log[k] for k in DEV)
        objective = (
            0.30 * b["ap"] + 0.30 * b["best_f1"] + 0.23 * c["ap"] + 0.17 * c["best_f1"]
        )
        log["objective"] = objective
        print(code, e, round(objective, 5), desc(b), desc(c), flush=True)
        hist.append(log)
        if objective > best:
            best = objective
            save_file(
                {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
                str(M / (code + ".safetensors")),
            )
        dump(R / (code + ".json"), hist)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("encoder")
    p.add_argument("--device", default="mps")
    p.add_argument("--mode", choices=["general", "special", "all"], default="all")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batches", type=int, default=80)
    p.add_argument("--seed", type=int, default=166)
    a = p.parse_args()
    torch.set_num_threads(4)
    print("loading", a.encoder, time.strftime("%T"), flush=True)
    Z = np.concatenate([targets(part) for part in TRAIN])
    X = torch.from_numpy(stack(TRAIN, a.encoder))
    devset = {}
    for k in DEV:
        r, s, _ = metadata(k)["ix"].T
        devset[k] = (
            torch.from_numpy(stack([k], a.encoder)),
            torch.from_numpy(stack([k], a.encoder, True))
            if a.mode != "general"
            else None,
            r,
            s,
            reference(k).max(1) > 0,
        )
    for special in [False, True]:
        if (a.mode == "general" and special) or (a.mode == "special" and not special):
            continue
        S = torch.from_numpy(stack(TRAIN, a.encoder, True)) if special else None
        fit(a.encoder, special, a.device, a.seed, a.epochs, a.batches, X, S, Z, devset)


if __name__ == "__main__":
    main()
