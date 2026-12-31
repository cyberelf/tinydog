"""Fine temporal discrimination with separate supervision for dog and dog_noise.

A two-layer bidirectional recurrent head complements local convolutions.
All feature statistics and network parameters are learned on training sources.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE
from dense11 import batches, grid_labels, norm, normalize, readout
from fit12 import RES, M, read
from learning import display, save, stats, training_truth
from prep import anno
from tempo12 import chunks, inputs, prepare
from torch import nn
from torch.nn import functional as F


def supervision(p, files):
    if p not in ("room", "strong"):
        raise ValueError(p)
    rows = json.loads((CACHE / p / "supervision.json").read_text())
    y = grid_labels(files, rows)
    r = np.zeros((len(y), 3), dtype="f")
    if p == "strong":
        dog, noise = [anno("train", (k,)) for k in ("dog", "dog_noise")]
    for (s, n, a, b), v in zip(files, rows, strict=True):
        center = 0.04 * np.arange(b - a) + 0.02
        if p == "strong":
            name = Path(s).name
            types = [dog[name], noise[name]]
        else:
            types = [v["bark"], v["rough"] + v["pant"]]
        for k, row in enumerate(types):
            for l, u in row:
                r[a:b, k] = np.maximum(r[a:b, k], (center >= l) & (center < u))
        r[a:b, 2] = bool(v["broad"])
    if p == "strong":
        if np.sum((r[:, :2].max(1) > 0) != (y[:, 0] > 0)) > 12:
            raise ValueError("frame labels inconsistent")
    return np.column_stack([y, r])


class Detector(nn.Module):
    def __init__(self, widths, hidden=96, drop=0.32):
        super().__init__()
        self.widths = widths
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Linear(k, 64), nn.LayerNorm(64), nn.SiLU()) for k in widths
        )
        self.augment = nn.Dropout1d(drop)
        self.local = nn.Sequential(
            nn.Conv1d(len(widths) * 64, 256, 5, padding=2), nn.GLU(1)
        )
        self.entry = nn.LayerNorm(128)
        self.rnn = nn.LSTM(128, hidden, 2, batch_first=True, bidirectional=True)
        self.final = nn.LayerNorm(2 * hidden)
        self.frame = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, 3))
        self.end = nn.Sequential(
            nn.Linear(6 * hidden + 6, 96), nn.SiLU(), nn.Dropout(drop), nn.Linear(96, 1)
        )
        self.any = nn.Linear(2 * hidden, 1)

    def forward(self, x, m):
        x = self.augment(x.transpose(1, 2)).transpose(1, 2)
        f = torch.cat(
            [
                a(z)
                for a, z in zip(self.branches, x.split(self.widths, -1), strict=True)
            ],
            -1,
        )
        mask = m.unsqueeze(-1)
        c = self.local((f * mask).transpose(1, 2)).transpose(1, 2)
        h = self.rnn(self.entry(c) * mask)[0]
        h = self.final(h) * mask
        f = self.frame(h)
        local = torch.cat((f, h), -1).masked_fill(~mask, -20).transpose(1, 2)
        peak = F.max_pool1d(local, 25, 1, 12).transpose(1, 2)
        mean = F.avg_pool1d(h.transpose(1, 2), 25, 1, 12).transpose(1, 2)
        win = self.end(torch.cat([peak, h, mean, f], -1))
        whole = self.any(h.masked_fill(~mask, -10).amax(1, keepdim=True)).expand_as(win)
        return torch.cat([f, win, peak[:, :, :1], whole], -1)


def objective(z, t, m):
    frame, win, keep, dog, noise, whole = t.unbind(-1)
    f, d, n, w, peak, g = z.unbind(-1)

    def loss(a, b, v):
        return (
            F.binary_cross_entropy_with_logits(a, b, reduction="none") * v
        ).sum() / v.sum().clamp_min(1)

    # Mark only decisions with a full second of audio as window targets.
    return (
        loss(f, frame, m)
        + 0.24 * loss(d, dog, m)
        + 0.23 * loss(n, noise, m)
        + 0.42 * loss(w, win, keep)
        + 0.44 * loss(peak, win, keep)
        + 0.08 * loss(g, whole, m)
    )


@torch.inference_mode()
def evaluate(net, data, files):
    net.eval()
    x, left, n, _ = data
    out = [None] * len(files)
    for ids in batches(files, 32):
        size = n[ids]
        # Using the same padded length at training and inference keeps the
        # backward recurrent context consistent on short recordings.
        width = max(256, ((max(size) + 31) // 32) * 32)
        valid = np.arange(width)[None, :] < size[:, None]
        t = left[ids, None] + np.minimum(np.arange(width), size[:, None] - 1)
        m = torch.from_numpy(valid).to(x.device)
        z = net(x[torch.from_numpy(t).to(x.device)].float(), m).cpu().numpy()
        for j, row in zip(ids, z, strict=True):
            k = files[j][1]
            y = row[: n[j]]
            out[j] = readout(y[:, [0, 3, 4, 5]], k)
    return np.concatenate(out)


def combined(v):
    return 0.45 * v[:, 0] + 0.55 * v[:, 1]


def fit(p, name, keys, device, seeds, epochs):
    dev = {"strong": "valid", "room": "cal"}[p]
    x, f, widths = inputs(p, keys)
    y = supervision(p, f)
    v, items, dims = inputs(dev, keys)
    assert widths == dims
    mu, sd = norm(x)
    normalize(x, mu, sd)
    normalize(v, mu, sd)
    tr = prepare(x, f, y, device)
    va = prepare(v, items, None, device)
    ref = training_truth(dev)
    del x, y, v
    heads = []
    predictions = []
    print(name, widths, time.strftime("%T"), flush=True)
    for seed in seeds:
        started = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Detector(widths).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.027)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
        avg = []
        for ep in range(1, epochs + 1):
            net.train()
            value = 0.0
            for x, mask, y in chunks(tr, rng, bs=40):
                opt.zero_grad(set_to_none=True)
                val = objective(net(x, mask), y, mask)
                val.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()
                value = value + val.detach()
            if not np.isfinite(value.item()):
                raise ValueError("training failure")
            sched.step()
            if ep == 1 or ep % 4 == 0:
                pred = evaluate(net, va, items)
                display(
                    f"{name}-{seed} {ep} {time.time() - started:.1f}s",
                    stats(combined(pred), ref),
                )
            if ep >= epochs // 2 and (ep % 2 == 0 or ep == epochs):
                avg.append(
                    {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                )
        state = {k: torch.stack([v[k] for v in avg]).mean(0) for k in avg[0]}
        net.load_state_dict(state)
        heads.append(f"{name}_{seed}.pt")
        torch.save(
            dict(
                state=state,
                mu=torch.from_numpy(mu),
                sd=torch.from_numpy(sd),
                widths=widths,
            ),
            M / heads[-1],
        )
        predictions.append(evaluate(net, va, items))
        z = combined(np.mean(predictions, 0))
        display(f"{name} SWA {seed}", stats(z, ref))
    np.save(CACHE / dev / (name + ".npy"), z)
    np.save(CACHE / dev / (name + "_heads.npy"), np.mean(predictions, 0))
    save(
        dict(
            cfg=dict(name=name, part=p, keys=keys, seeds=seeds, epochs=epochs),
            heads=heads,
            metrics=stats(z, ref),
        ),
        RES / (name + ".json"),
    )


def predict(p, name, device):
    path = CACHE / p / (name + ".npy")
    if path.is_file():
        return np.load(path)
    conf = read(name)
    x, files, widths = inputs(p, conf["cfg"]["keys"])
    pred = []
    for i, fn in enumerate(conf["heads"]):
        h = torch.load(M / fn, weights_only=True, map_location="cpu")
        assert widths == h["widths"]
        if not i:
            normalize(x, h["mu"].numpy(), h["sd"].numpy())
            va = prepare(x, files, None, device)
        net = Detector(widths)
        net.load_state_dict(h["state"])
        pred.append(evaluate(net.to(device), va, files))
    z = combined(np.mean(pred, 0))
    np.save(path, z)
    return z


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["strong", "room"])
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1249, 1259, 1277])
    args = ap.parse_args()
    torch.set_num_threads(3)
    fit(args.part, args.name, args.keys, args.device, args.seeds, args.epochs)
