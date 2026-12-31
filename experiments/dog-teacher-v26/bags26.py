"""Weak domestic labels enter one bag loss per clip. No full-clip positive tiling."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from cache11 import CACHE
from cells25 import features, layout, target
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from model25 import Network
from partial26 import MODELS, RES, WEAK, data, outputs, partial
from torch.nn import functional as F
from train25 import examples, normalized, predict, sample, schedule

STRONG = ["room", "animal", "extra"]
OPTIONS = {
    "base": (0.0, 0.0),
    "file": (0.42, 0.0),
    "distill": (0.0, 0.55),
    "both": (0.42, 0.55),
}


def supervision(part):
    _, _, l, s = layout(part)
    ok = usable(part)
    # Per row: three direct local targets, three weights, and bag supervision.
    if part == WEAK:
        g, st, keep, tags = data()
        if not np.array_equal(keep, ok):
            raise ValueError("changed training mask")
        t, m = partial(outputs(), "soft")
        i = s[g] + 5 * (np.arange(len(g)) - st[g])
        if np.any(i >= s[g] + l[g]):
            raise ValueError("window offsets")
        a = np.zeros((l.sum(), 8), "f")
        a[i, 2] = t
        a[i, 5] = m
        a[i, 6] = 1.0
        a[i, 7] = tags[g]
        w = np.ones(len(l), "f")
        if not np.all(np.add.reduceat(a[:, 6], s) == np.bincount(g)):
            raise ValueError("instance count")
    else:
        y = target(part)
        a = np.pad(y, ((0, 0), (0, 2)))
        hit = np.maximum.reduceat(y[:, 0], s)
        w = np.ones(len(l), "f")
        if part == "extra":
            w *= np.where(hit, 0.8, 0.24)
        if part == "animal":
            w *= 0.63
    return a, l, w, ok


def corpus(include_weak, device):
    src = STRONG + ([WEAK] if include_weak else [])
    chunks = []
    rows = 0
    for p in src:
        x = features(p)
        y, n, w, ok = supervision(p)
        idx = np.flatnonzero(np.repeat(ok, n))
        chunks.append((p, x, idx, y, n[ok], w[ok]))
        rows += len(idx)
    d = chunks[0][1].shape[1]
    total = 0
    a, b = np.zeros((2, d), "d")
    for p, x, idx, _, _, _ in chunks:
        if p == WEAK:
            continue
        for j in range(0, len(idx), 4096):
            q = x[idx[j : j + 4096]].astype("f")
            a += q.sum(0, dtype="d")
            b += (q * q).sum(0, dtype="d")
            total += len(q)
    mu = (a / total).astype("f")
    sd = np.sqrt(np.maximum(b / total - (a / total) ** 2, 0.005**2)).astype("f")
    matrix = np.empty((rows, d + 8), "f")
    lengths = []
    weights = []
    offset = 0
    for p, x, idx, y, n, w in chunks:
        for j in range(0, len(idx), 4096):
            ix = idx[j : j + 4096]
            matrix[offset : offset + len(ix), :-8] = normalized(x[ix], mu, sd)
            matrix[offset : offset + len(ix), -8:] = y[ix]
            offset += len(ix)
        lengths.extend(n)
        weights.extend(w)
    if offset != rows or rows != sum(lengths):
        raise ValueError("wrong number of cells")
    return (
        torch.from_numpy(matrix).to(device),
        np.asarray(lengths),
        np.array(weights, "f"),
        mu,
        sd,
    )


def loss(pred, gold, file_weight, mask, weights):
    bag, local = weights
    t = gold[:, :, :3]
    valid = gold[:, :, 3:6] * mask.unsqueeze(-1)
    inst = gold[:, :, 6] * mask
    weak = inst.max(1).values
    target = gold[:, 0, 7]
    scale = pred.new_tensor([0.45, 0.55, 1.0])
    # Average each recording independently, then apply source weights.
    point = (F.softplus(pred) - t * pred) * valid * scale
    strong_err = point.sum((1, 2)) / ((valid * scale).sum((1, 2)).clamp_min(1.0))
    pseudo_err = point.sum((1, 2)) / (inst.sum(1).clamp_min(1.0))
    # Tempered log-mean-exp preserves a short, isolated bark in a positive bag.
    z = pred[:, :, 2]
    pool_in = (z / 0.44).masked_fill(inst == 0, -40.0)
    score = (
        0.44 * (torch.logsumexp(pool_in, 1) - torch.log(inst.sum(1).clamp_min(1.0)))
        + 0.64
    )
    file_err = F.softplus(score) - score * target
    cost = (1.0 - weak) * strong_err + weak * (
        bag * file_err * (0.7 + 0.3 * target) + local * pseudo_err
    )
    return (cost * file_weight).sum() / file_weight.sum().clamp_min(1.0)


def write(p, name, raw):
    z = raw[:, 0]
    if len(z) != len(boundaries(p)[0]) or not np.isfinite(z).all():
        raise ValueError("row alignment")
    np.save(CACHE / p / (name + ".npy"), z)
    return z


@torch.no_grad()
def average(ref, net, count):
    for v, w in zip(ref.parameters(), net.parameters(), strict=True):
        v.lerp_(w, 1.0 / count)


def apply(p, key, device="cpu"):
    cfg = json.loads((RES / (key + ".json")).read_text())["cfg"]
    chk = torch.load(MODELS / (key + ".pt"), map_location="cpu", weights_only=True)
    if cfg != chk["recipe"]:
        raise ValueError("version")
    x = examples(p, chk["mu"].numpy(), chk["sd"].numpy(), device)
    net = Network(len(chk["mu"]), "direct").to(device)
    z = []
    for state in chk["states"]:
        net.load_state_dict(state)
        z.append(predict(net, x))
    return write(p, key, np.mean(z, 0))


def train(mode, device, seeds, epochs, budget, ds):
    key = "w26_bag_" + mode
    path = RES / (key + ".json")
    cfg = {
        "key": key,
        "seeds": seeds,
        "epochs": epochs,
        "budget": budget,
        "parts": STRONG + ([WEAK] if mode != "base" else []),
        "mode": mode,
        "weights": list(OPTIONS[mode]),
    }
    if path.exists():
        if json.loads(path.read_text())["cfg"] != cfg:
            raise ValueError("recipe")
        return
    pack, n, w, mu, sd = ds
    w = torch.tensor(w, device=device)
    start = n.cumsum() - n
    p = "cal"
    good = usable(p)[boundaries(p)[0]]
    val = examples(p, mu, sd, device)
    y = truth(p)[good]
    states = []
    pred = []
    print(key, len(n), pack.shape, time.strftime("%T"), flush=True)
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Network(len(mu), "direct").to(device)
        avg = deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.065)
        anneal = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, epochs, eta_min=0.00013
        )
        count = 0
        for epoch in range(1, epochs + 1):
            net.train()
            values = []
            for span, ids in schedule(n, budget, rng):
                obs, m = sample(pack, n, start, span, ids)
                opt.zero_grad(set_to_none=True)
                z, _, _ = net(obs[:, :, :-8], m)
                v = loss(
                    z,
                    obs[:, :, -8:],
                    w[torch.as_tensor(ids, device=device)],
                    m,
                    OPTIONS[mode],
                )
                v.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
                opt.step()
                values.append(v.detach())
            anneal.step()
            if epoch > epochs // 2:
                count += 1
                average(avg, net, count)
            if epoch in (1, epochs // 2, epochs):
                current = avg if count else net
                v = predict(current, val)
                display(
                    key
                    + " "
                    + str(seed)
                    + " "
                    + str(epoch)
                    + " "
                    + time.strftime("%T")
                    + f" {float(torch.stack(values).mean().cpu()):.4f}",
                    stats(v[good, 0], y),
                )
        states.append(
            {k: v.detach().cpu().clone() for k, v in avg.state_dict().items()}
        )
        pred.append(v)
    z = write(p, key, np.mean(pred, 0))
    q = stats(z[good], y)
    display("average " + key, q)
    torch.save(
        {
            "recipe": cfg,
            "states": states,
            "mu": torch.from_numpy(mu),
            "sd": torch.from_numpy(sd),
        },
        MODELS / (key + ".pt"),
    )
    save({"cfg": cfg, "metrics": q, "files": len(n)}, path)
    apply("weak", key, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="+", choices=OPTIONS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--budget", type=int, default=7200)
    ap.add_argument("--seeds", nargs="+", type=int, default=[2609, 2617, 2621])
    args = ap.parse_args()
    torch.set_num_threads(2)
    for use in [False, True]:
        chosen = [k for k in args.modes if (k != "base") == use]
        if chosen:
            ds = corpus(use, args.device)
            for mode in chosen:
                train(mode, args.device, args.seeds, args.epochs, args.budget, ds)
            del ds
