"""Learn nested 20 ms, 100 ms, 500 ms and 1 s decisions on one timeline.
No label dilation, tolerated boundary collar, or evaluation-grid interpolation.
"""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE
from dense11 import norm, normalize
from learn13 import truth
from learning import display, save, stats
from tiles14 import count, data, labels
from torch import nn
from torch.nn import functional as F

from domain14 import MODEL, RES


def later(x, amount):
    if not amount:
        return x
    if amount >= x.shape[1]:
        return torch.zeros_like(x)
    return torch.cat((x[:, amount:], torch.zeros_like(x[:, :amount])), 1)


class Join(nn.Module):
    def __init__(self, d, n, span, drop):
        super().__init__()
        self.n, self.span = n, span
        self.dense = nn.Sequential(
            nn.Linear(n * d, 2 * d), nn.GLU(), nn.Dropout(drop), nn.Linear(d, d)
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        spl = [later(x, i * self.span) for i in range(self.n)]
        y = self.dense(torch.cat(spl, dim=-1))
        return self.norm(y + sum(spl) / self.n)


class Context(nn.Module):
    def __init__(self, d, k, p):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Sequential(
            nn.Linear(d * 3, d * 2), nn.GLU(), nn.Dropout(p), nn.Linear(d, d)
        )
        self.k = k

    def forward(self, x, m):
        k = self.k
        z = self.norm(x) * m
        prev = torch.cat((torch.zeros_like(z[:, :k]), z[:, :-k]), 1)
        return (x + self.fc(torch.cat((prev, z, later(z, k)), -1))) * m


class Detector(nn.Module):
    def __init__(self, widths, h=64, d=32, drop=0.24):
        super().__init__()
        self.widths = widths
        self.noise = nn.Dropout1d(drop)
        self.front = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(w, 48), nn.LayerNorm(48), nn.GELU())
                for w in widths
            ]
        )
        self.mix = nn.Linear(48 * len(widths), h)
        self.encoder = nn.ModuleList([Context(h, k, drop) for k in (1, 2, 4, 8)])
        self.frame = nn.Sequential(nn.Linear(2 * h, 2 * d), nn.LayerNorm(2 * d))
        self.layers = nn.ModuleList(
            [Join(d, 5, 1, drop), Join(d, 5, 5, drop), Join(d, 2, 25, drop)]
        )
        self.output = nn.ModuleList([nn.Linear(d, 1) for i in range(4)])
        self.present = nn.Sequential(
            nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1)
        )

    def forward(self, x, valid):
        keep = valid.unsqueeze(-1)
        v = self.noise(x.transpose(1, 2)).transpose(1, 2)
        parts = [
            f(q) for f, q in zip(self.front, v.split(self.widths, dim=-1), strict=True)
        ]
        y = self.mix(torch.cat(parts, -1)) * keep
        for f in self.encoder:
            y = f(y, keep)
        mean = y.sum(1, keepdim=True) / keep.float().sum(1, keepdim=True).clamp(min=1)
        peak = y.masked_fill(~keep, -100).amax(1, keepdim=True)
        g = self.present(torch.cat((mean, peak), -1))
        m = keep.expand(-1, -1, 2).reshape(len(x), -1, 1)
        cells = (
            self.frame(torch.cat((y, mean.expand_as(y)), -1)).reshape(
                len(x), 2 * x.shape[1], -1
            )
            * m
        )
        out = [self.output[0](cells)]
        for layer, linear in zip(self.layers, list(self.output)[1:], strict=True):
            cells = layer(cells) * m
            out.append(linear(cells))
        return torch.cat(out, -1), g[:, :, 0]


def supervision(result, labels, mask, focus):
    z, g = result
    b = labels.shape[0]
    y, keep = labels.reshape(b, -1, 4, 2).unbind(-1)
    ticks = mask.unsqueeze(2).expand(-1, -1, 2).reshape(b, -1, 1).float()
    # A cropped batch must never use labels outside its right boundary.
    sizes = ticks.sum(1, keepdim=True)
    pos = torch.arange(z.shape[1], device=z.device).view(1, -1, 1)
    spans = torch.tensor([1, 5, 25, 50], device=z.device).view(1, 1, 4)
    keep = keep * ticks * ((pos + spans <= sizes) | (pos == 0))
    raw = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    if focus > 0:
        raw = raw * (0.35 + 0.65 * (1 - torch.exp(-raw)).pow(focus))
    coeff = torch.tensor([0.28, 0.28, 0.55, 1.0], device=z.device)
    loss = ((raw * keep).sum((0, 1)) / keep.sum((0, 1)).clamp(min=1) * coeff).sum()
    target = (y[:, :, :1] * ticks).amax(1)
    aux = F.binary_cross_entropy_with_logits(g, target)
    # One 1 s interval covers two adjacent, non-overlapping 500 ms intervals.
    q = z[:, :, 2:3]
    pair = torch.maximum(q, later(q, 25)).squeeze(2)
    consistency = (
        F.binary_cross_entropy_with_logits(pair, y[:, :, 3], reduction="none")
        * keep[:, :, 3]
    ).sum() / keep[:, :, 3].sum().clamp(min=1)
    return loss + 0.16 * aux + 0.28 * consistency


def prepare(x, files, y, device):
    a = np.array([u[2] for u in files])
    n = np.array([u[3] - u[2] for u in files])
    return (
        torch.from_numpy(x).to(device),
        a,
        n,
        None if y is None else torch.from_numpy(y).to(device),
    )


def schedule(a, n, rng, bs, width):
    rows = []
    for i, s in enumerate(n):
        if s <= width:
            rows.append((a[i], s))
        else:
            k = int(np.ceil((s - 64) / (width - 64)))
            for start in np.linspace(0, s - width, k, dtype=int):
                rows.append((a[i] + start, width))
    bins = np.array(rows, dtype=int)
    rng.shuffle(bins)
    for i in range(0, len(bins), bs):
        yield bins[i : i + bs].T


def pick(x, a, n, width):
    grid = np.arange(width)[None, :]
    loc = np.minimum(grid, n[:, None] - 1) + a[:, None]
    valid = torch.from_numpy(grid < n[:, None]).to(x.device)
    return torch.from_numpy(loc).to(x.device), valid


@torch.inference_mode()
def predict(net, pack, files, bs=32):
    net.eval()
    x, a, n, _ = pack
    preds = [None] * len(files)
    order = n.argsort()
    for i in range(0, len(order), bs):
        ids = order[i : i + bs]
        width = max(32, ((n[ids].max() + 31) // 32) * 32)
        loc, mask = pick(x, a[ids], n[ids], width)
        z, g = net(x[loc].float(), mask)
        z = z.cpu().numpy()
        g = g.cpu().numpy()
        for j, k in enumerate(ids):
            w = np.arange(count(files[k][1])) * 25
            v = z[j]
            second = np.minimum(w + 25, len(v) - 1)
            half = np.maximum(v[w, 2], v[second, 2])
            if files[k][1] < 8000:
                half = v[w, 2]
            fine = np.stack(
                [v[np.minimum(w + d, len(v) - 1), 1] for d in range(0, 50, 5)]
            )
            preds[k] = np.column_stack(
                [v[w, 3], half, fine.max(0), np.full(len(w), g[j, 0])]
            )
    return np.vstack(preds)


def combine(v):
    return v[:, 0] * 0.64 + v[:, 1] * 0.29 + v[:, 2] * 0.07


def fit(key, part, views, device, seeds, epochs, batch=32, focus=0.0, width=256):
    dest = dict(strong="valid", room="cal")[part]
    x, files, dims = data(part, views)
    y = labels(part)
    mu, sd = norm(x)
    normalize(x, mu, sd)
    v, devfiles, d = data(dest, views)
    if d != dims:
        raise ValueError("view order")
    normalize(v, mu, sd)
    train = prepare(x, files, y, device)
    dev = prepare(v, devfiles, None, device)
    gold = truth(dest)
    del x, v, y
    models = []
    all_scores = []
    print(key, part, views, dims, device, time.strftime("%T"), flush=True)
    t = time.time()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = Detector(dims).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=0.00012
        )
        states = []
        x, a, n, tgt = train
        for ep in range(epochs):
            net.train()
            tot = 0
            for j, s in schedule(a, n, rng, batch, width):
                ii, m = pick(x, j, s, width)
                opt.zero_grad(set_to_none=True)
                o = net(x[ii].float(), m)
                loss = supervision(o, tgt[ii], m, focus)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                tot = tot + loss.detach()
            sched.step()
            if not np.isfinite(tot.item()):
                raise ValueError("failed optimization")
            if ep >= int(epochs * 0.55) and (ep % 2 == 0 or ep + 1 == epochs):
                states.append(
                    {k: z.detach().cpu().clone() for k, z in net.state_dict().items()}
                )
            if ep == 0 or (ep + 1) % 5 == 0:
                z = combine(predict(net, dev, devfiles))
                display(
                    f"{key} {seed} epoch {ep + 1} {time.time() - t:.1f}s",
                    stats(z, gold),
                )
        state = {k: torch.stack([s[k] for s in states]).mean(0) for k in states[0]}
        net.load_state_dict(state)
        raw = predict(net, dev, devfiles)
        all_scores.append(raw)
        f = key + "_" + str(seed) + ".pt"
        torch.save(
            dict(weights=state, mean=torch.from_numpy(mu), sd=torch.from_numpy(sd)),
            MODEL / f,
        )
        models.append(f)
        display(f"{key} {seed} mean", stats(combine(raw), gold))
    raw = np.mean(all_scores, axis=0)
    z = combine(raw)
    np.save(CACHE / dest / (key + ".npy"), z)
    np.save(CACHE / dest / (key + "_components.npy"), raw)
    metrics = stats(z, gold)
    display(key, metrics)
    save(
        dict(
            key=key,
            source=part,
            views=views,
            dims=dims,
            epochs=epochs,
            seeds=seeds,
            focus=focus,
            models=models,
            metrics=metrics,
        ),
        RES / (key + ".json"),
    )


def apply(p, key, device):
    c = json.loads((RES / (key + ".json")).read_text())
    x, files, dims = data(p, c["views"])
    assert dims == c["dims"]
    out = []
    for i, f in enumerate(c["models"]):
        state = torch.load(MODEL / f, map_location="cpu", weights_only=True)
        if i == 0:
            normalize(x, state["mean"].numpy(), state["sd"].numpy())
            pack = prepare(x, files, None, device)
        net = Detector(dims).to(device)
        net.load_state_dict(state["weights"])
        out.append(predict(net, pack, files))
    v = np.mean(out, axis=0)
    np.save(CACHE / p / (key + "_components.npy"), v)
    np.save(CACHE / p / (key + ".npy"), combine(v))
    return combine(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("views", nargs="+")
    ap.add_argument("--part", default="strong", choices=["strong", "room"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=23)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1409, 1423, 1427])
    ap.add_argument("--focus", type=float, default=0.0)
    a = ap.parse_args()
    torch.set_num_threads(3)
    fit(a.key, a.part, a.views, a.device, a.seeds, a.epochs, a.batch, a.focus)
