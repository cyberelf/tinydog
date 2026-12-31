"""Train short temporal networks with cross-window consistency, optional weak supervision."""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE, index
from halfgrid import counts, half_truth, locations
from learning import DEV, ROOT, cert, display, save, stats, training_truth
from torch import nn
from torch.nn import functional as F


def inputs(part, sources):
    base = CACHE / part
    x = np.column_stack(
        [np.load(base / ("half_" + s + ".npy")) for s in sources]
    ).astype("f")
    n = counts(index(part)["files"])
    assert len(x) == sum(n)
    return x, n


def training(part, sources):
    x, n = inputs(part, sources)
    if part == "weak":
        meta = json.loads((CACHE / part / "supervision.json").read_text())
        y = np.zeros(len(x), bool)
        z = np.array(["Dog" in f["weak"] for f in meta])
        w = np.zeros(len(n))
    else:
        y = half_truth(part)
        z = np.maximum.reduceat(y, n.cumsum() - n)
        w = np.where(z, 1.0, 0.3) if part == "extra" else np.ones(len(n))
    return x, n, y, z, w


def pad(x, n):
    g, p = locations(n)
    batch = torch.zeros(len(n), max(n), *x.shape[1:])
    batch[g, p] = torch.as_tensor(x, dtype=torch.float32)
    return batch


def prep(x, n, mu=None, sd=None):
    if mu is None:
        mu = x.mean(0)
        sd = x.std(0).clip(0.025)
    return (
        pad(np.clip((x - mu) / sd, -6, 6), n),
        torch.arange(max(n))[None, :] < torch.as_tensor(n)[:, None],
        mu,
        sd,
    )


def soft_union(y):
    # logit of 1-(1-p_left)*(1-p_right), computed on the logit scale.
    a, b = y[:, :-1], y[:, 1:]
    return torch.logsumexp(torch.stack([a, b, a + b]), 0)


class Residual(nn.Module):
    def __init__(self, width, dilation, drop):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(width, width, 1),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x, m):
        z = self.m((self.norm(x) * m).transpose(1, 2)).transpose(1, 2)
        return x + z * m


class EpisodeNet(nn.Module):
    def __init__(self, d, width=64, dilations=(1, 2), drop=0.24, global_context=True):
        super().__init__()
        self.dropout = nn.Dropout1d(drop)
        self.input = nn.Sequential(
            nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(drop * 0.5)
        )
        self.cells = nn.ModuleList([Residual(width, k, drop) for k in dilations])
        self.context = global_context
        self.feat = nn.Sequential(
            nn.Linear(width * 3 if global_context else width, width),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.half_head = nn.Linear(width, 1)
        self.direct = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1)
        )
        self.bag = nn.Linear(2 * width, 1)

    def forward(self, x, mask):
        m = mask[:, :, None]
        x = self.dropout(x.transpose(1, 2)).transpose(1, 2)
        z = self.input(x) * m
        for cell in self.cells:
            z = cell(z, m)
        peak = z.masked_fill(~m, -1e4).amax(1, keepdim=True)
        mean = z.sum(1, keepdim=True) / m.sum(1, keepdim=True)
        context = torch.cat([peak, mean], -1)
        bag = self.bag(context)[:, 0, 0]
        h = self.feat(
            torch.cat([z, context.expand(-1, z.size(1), -1)], -1) if self.context else z
        )
        h = h + z
        y = self.half_head(h).squeeze(-1)
        a, b = h[:, :-1], h[:, 1:]
        direct = self.direct(
            torch.cat([(a + b) * 0.5, torch.maximum(a, b)], -1)
        ).squeeze(-1)
        return y, soft_union(y), direct, bag


def bce(z, y, w):
    return (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum() / (
        w.sum().clamp(min=1)
    )


def loss(pred, m, y, z, w, weak_w):
    short, win, direct, clip = pred
    wt = w[:, None] * m
    binary = torch.maximum(y[:, :-1], y[:, 1:])
    half = bce(short, y, wt)
    full = bce(win, binary, wt[:, 1:])
    extra = bce(direct, binary, wt[:, 1:])
    peak = short.masked_fill(~m, -1e4).amax(1)
    file_w = torch.where(w > 0, w, weak_w)
    bag = bce(clip, z, file_w)
    instance = bce(peak, z, file_w)
    return 0.45 * half + 0.65 * full + 0.50 * extra + 0.10 * bag + 0.10 * instance


@torch.inference_mode()
def score(model, x, m):
    model.eval()
    rows = []
    for i in range(0, len(m), 96):
        a = m[i : i + 96]
        y, v, d, z = model(x[i : i + 96], a)
        rows.append(
            torch.stack([v, d, z[:, None].expand_as(v), y[:, :-1], y[:, 1:]], -1)[
                a[:, 1:]
            ].numpy()
        )
    return np.vstack(rows)


def combined(v):
    return 0.55 * v[:, 0] + 0.45 * v[:, 1]


def single(data, dev, cfg, seed, netcfg, trace=False):
    x, n, y, f, w = data
    torch.manual_seed(seed)
    inp, mask, mu, sd = prep(x, n)
    xv, mv, _, _ = prep(*dev, mu, sd)
    y = pad(y, n)
    f, w = [torch.tensor(v, dtype=torch.float32) for v in (f, w)]
    m = EpisodeNet(x.shape[-1], **netcfg)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.025)
    epochs = cfg.get("epochs", 26)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)
    batch_size = cfg.get("batch", 48)
    snapshots = []
    for epoch in range(epochs):
        m.train()
        for i in torch.randperm(len(n)).split(batch_size):
            pred = m(inp[i], mask[i])
            l = loss(pred, mask[i], y[i], f[i], w[i], cfg.get("weak_factor", 0.75))
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sch.step()
        if epoch + 1 in [epochs // 2, epochs * 3 // 4, epochs]:
            snapshots.append({k: t.detach().clone() for k, t in m.state_dict().items()})
            if trace:
                v = score(m, xv, mv)
                display(
                    "step " + str(epoch + 1),
                    stats(combined(v), training_truth(cfg["dev"])),
                )
    state = {k: torch.stack([p[k] for p in snapshots]).mean(0) for k in snapshots[0]}
    m.load_state_dict(state)
    return dict(
        weights=state, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd), config=netcfg
    ), score(m, xv, mv)


def predict(head, dev):
    checkpoint = torch.load(head, weights_only=True, map_location="cpu")
    model = EpisodeNet(dev[0].shape[-1], **checkpoint["config"])
    model.load_state_dict(checkpoint["weights"])
    x, m, _, _ = prep(*dev, checkpoint["mu"].numpy(), checkpoint["sd"].numpy())
    return score(model, x, m)


def fit(cfg):
    parts = cfg["parts"]
    dev = cfg["dev"]
    name = cfg["name"]
    sources = cfg["sources"]
    cert(name, parts)
    if dev not in DEV:
        raise ValueError(dev)
    data = [
        np.concatenate(a)
        for a in zip(*(training(p, sources) for p in parts), strict=True)
    ]
    val = inputs(dev, sources)
    truth = training_truth(dev)
    print(name, data[0].shape, "dev", dev, flush=True)
    t = time.time()
    preds = []
    heads = []
    for i, seed in enumerate(cfg.get("seeds", [1101, 1103, 1109])):
        net = dict(
            width=cfg.get("width", 64),
            dilations=cfg.get("dilations", [1, 2]),
            drop=cfg.get("drop", 0.25),
            global_context=cfg.get("context", True),
        )
        p, v = single(data, val, cfg, seed, net, i == 0)
        preds.append(v)
        head = name + "_" + str(seed) + ".pt"
        heads.append(head)
        torch.save(p, ROOT / "models" / head)
        scores = np.mean(preds, axis=0)
        display(
            name + " " + str(seed) + " " + str(round(time.time() - t)) + "s",
            stats(combined(scores), truth),
        )
    np.save(CACHE / dev / (name + ".npy"), scores)
    d = {
        k: stats(z, truth)
        for k, z in zip(
            ["primary", "union", "direct"],
            [combined(scores), scores[:, 0], scores[:, 1]],
            strict=True,
        )
    }
    save(dict(cfg=cfg, heads=heads, metrics=d), ROOT / "results" / (name + ".json"))
    return scores


def experiment(key, kind):
    parts = {
        "room": ["room"],
        "strong": ["strong"],
        "extra": ["room", "extra"],
        "plus": ["room", "extra", "weak"],
        "both": ["room", "strong"],
    }[key]
    modes = {
        "small": ["tag", "yam"],
        "embed": ["tag", "yam", "repr"],
        "wide": ["tag", "yam", "wide"],
        "all": ["tag", "yam", "wide", "repr"],
        "dog": ["tag", "yam", "canine"],
        "full": ["tag", "yam", "wide", "repr", "canine"],
    }
    return dict(
        parts=parts,
        name="seq_" + key + "_" + kind,
        dev="valid" if key == "strong" else "cal",
        sources=modes[kind],
        drop=0.3 if "repr" in modes[kind] else 0.22,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("kinds", nargs="+")
    ap.add_argument("--threads", type=int, default=2)
    arg = ap.parse_args()
    torch.set_num_threads(arg.threads)
    for kind in arg.kinds:
        fit(experiment(arg.part, kind))
