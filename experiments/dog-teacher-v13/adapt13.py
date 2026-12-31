"""Fine-tune the final transformer block with frame, window and species losses.
Backbone activation caches contain audio only. Loss masks exclude padding and
overlapping block duplicates. Evaluation stitches original timelines before pooling.
"""

import argparse
import time

import numpy as np
import torch
from audio4 import E
from cache11 import CACHE, index
from learn13 import RES, TRAIN, M, assess, read, refs
from learning import display, save
from penult13 import ensure, raw
from safetensors.torch import load_file
from tables11 import layout
from torch import nn
from torch.nn import functional as F


class Last(nn.Module):
    def __init__(self, key):
        super().__init__()
        w = load_file(str(E / (key + ".safetensors")))
        prefix = "blocks.11."

        def layer(kind, name):
            k = prefix + name
            b = w.get(k + ".bias")
            weight = w[k + ".weight"]
            if kind == "norm":
                m = nn.LayerNorm(768, eps=1.0e-6)
            else:
                m = nn.Linear(weight.shape[1], weight.shape[0], bias=b is not None)
            m.weight = nn.Parameter(weight.float())
            if b is not None:
                m.bias = nn.Parameter(b.float())
            return m

        self.norm1 = layer("norm", "norm1")
        self.norm2 = layer("norm", "norm2")
        self.qkv = layer("linear", "attn.qkv")
        self.proj = layer("linear", "attn.proj")
        self.fc1 = layer("linear", "mlp.fc1")
        self.fc2 = layer("linear", "mlp.fc2")
        prefix = ""
        self.norm = layer("norm", "norm_frame" if key == "atst" else "norm")
        self.teacher = layer("linear", "strong_head")
        self.teacher.requires_grad_(False)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, 12, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c)
        x = x + self.proj(h)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        x = self.norm(x[:, -250:])
        return x, self.teacher(x)


class Model(nn.Module):
    def __init__(self, key, drop=0.26):
        super().__init__()
        self.encoder = Last(key)
        self.entry = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(drop),
            nn.Linear(768, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.shape = nn.Sequential(
            nn.Conv1d(128, 128, 5, padding=2, groups=8),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Conv1d(128, 128, 7, padding=6, dilation=2, groups=4),
        )
        self.h = nn.Sequential(nn.LayerNorm(128), nn.GELU())
        self.frame = nn.Linear(128, 10)
        self.window = nn.Sequential(
            nn.Linear(3 * 128 + 10, 96),
            nn.GELU(),
            nn.Dropout(drop * 0.7),
            nn.Linear(96, 4),
        )
        self.context = nn.Linear(128 * 2, 2)

    def forward(self, x, valid):
        h, original = self.encoder(x)
        y = self.entry(h.float())
        m = valid[:, :, None]
        z = self.h(y + self.shape((y * m).transpose(1, 2)).transpose(1, 2))
        f = self.frame(z)
        old = original.float()
        # Bias each temporal detector towards the pretrained dog family.
        initial = old[:, :, :8].amax(2, keepdim=True)
        f = torch.cat([f[:, :, :2] + 0.48 * (initial + 1.7), f[:, :, 2:]], -1)
        masked = torch.cat([f, z], -1) * m - 16.0 * (1.0 - m)
        pool = F.max_pool1d(masked.transpose(1, 2), 25, 1, 12).transpose(1, 2)
        avg = F.avg_pool1d((z * m).transpose(1, 2), 25, 1, 12).transpose(1, 2)
        w = self.window(torch.cat([pool, z, avg], -1))
        whole = torch.cat(
            [
                (z * m - 16.0 * (1.0 - m)).amax(1),
                (z * m).sum(1) / m.sum(1).clamp_min(1),
            ],
            1,
        )
        clip = self.context(whole).unsqueeze(1).expand(-1, y.shape[1], -1)
        return torch.cat([f, w, pool[:, :, :2], clip], -1)


def frame_targets(p):
    if p not in TRAIN:
        raise ValueError(p)
    r = refs(p)
    m = index(p)
    files = m["files"]
    n = files[-1][3]
    y = np.zeros((n, 14), dtype="f")
    for (_, samples, a, b), e in zip(files, r, strict=True):
        t = np.arange(b - a) * 0.04 + 0.02
        for q, (label, extent) in enumerate(
            [
                ("broad", 0.02),
                ("broad", 0.50),
                ("broad", 0.25),
                ("cat", 0.02),
                ("speech", 0.02),
                ("bark", 0.02),
                ("rough", 0.02),
                ("pant", 0.02),
            ]
        ):
            for l, h in e.get(label, []):
                y[a:b, q] = np.maximum(
                    y[a:b, q], (t + extent > l + 1.0e-7) & (t - extent < h - 1.0e-7)
                )
        for l, h in e["broad"]:
            for s, edge in enumerate((l, h)):
                y[a:b, 8 + s] = np.maximum(
                    y[a:b, 8 + s], np.exp(-0.5 * ((t - edge) / 0.055) ** 2)
                )
        y[a:b, 10] = float(bool(e["broad"]))
        y[a:b, 11] = float(p == "strong")
        y[a:b, 13] = float(p not in ("strong",))
    blocks = np.zeros((len(m["chunks"]), 250, 16), "f")
    for j, (a, b, l, r) in enumerate(m["chunks"]):
        blocks[j, l:r, :14] = y[a:b]
        blocks[j, l:r, 14] = 1.0
    assert int(blocks[:, :, 14].sum()) == n
    return blocks


def masks(m):
    ends = np.array([v[3] for v in m["files"]])
    out = np.zeros((len(m["chunks"]), 250), "f")
    for i, (a, b, l, r) in enumerate(m["chunks"]):
        stop = int(ends[np.searchsorted(ends, b, side="left")])
        out[i, : min(250, stop - a + l)] = 1
    assert out.sum() > 0
    return out


def objective(z, y, w):
    keep = y[:, :, 14]
    dom = y[:, :, 11]
    scene = y[:, :, 13]

    # Padded cells have zero loss for both domains.
    def choose(start):
        return z[:, :, start] * (1.0 - dom) + z[:, :, start + 1] * dom

    def loss(logit, target, weight):
        d = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        return (d * weight).sum() / weight.sum().clamp_min(1)

    def pair(start, label):
        return loss(choose(start), y[:, :, label], keep * w)

    aux = loss(z[:, :, 2:7], y[:, :, 3:8], (keep * w * scene)[:, :, None]) / 5.0
    edge = loss(z[:, :, 7:9], y[:, :, 8:10], (keep * w)[:, :, None])
    return (
        pair(0, 0)
        + 0.62 * pair(10, 1)
        + 0.25 * pair(12, 2)
        + 0.47 * pair(14, 1)
        + 0.12 * pair(16, 10)
        + 0.37 * aux
        + 0.075 * edge
    )


def windows(p, z, domain):
    m = index(p)
    files = m["files"]
    v = np.empty((files[-1][3], z.shape[-1]), "f")
    for j, (a, b, l, r) in enumerate(m["chunks"]):
        v[a:b] = z[j, l:r]
    g, a, b = layout(files)
    pos = np.arange(len(g)) - np.repeat(
        np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), np.bincount(g)
    )
    i = np.minimum(a + 12, b - 1)
    c = np.minimum(i + 1, b - 1)
    factor = (pos % 2) * 0.5
    center = v[i] * (1.0 - factor[:, None]) + v[c] * factor[:, None]
    t = a[:, None] + np.arange(25)
    frame = v[np.minimum(t, b[:, None] - 1)]

    def group(j):
        return np.column_stack(
            [
                center[:, 10 + j],
                center[:, 14 + j],
                frame[:, :, j].max(1),
                frame[:, :, j].mean(1),
                center[:, 16 + j],
                center[:, 12 + j],
            ]
        )

    return np.column_stack([group(domain), group(1 - domain)]).astype("f")


def scalar(raw):
    return raw[:, 0] * 0.42 + raw[:, 1] * 0.20 + raw[:, 2] * 0.31 + raw[:, 4] * 0.07


@torch.inference_mode()
def evaluate(net, p, key, domain, device, batch=24):
    net.eval()
    blocks = raw(p, key)
    mask = masks(index(p))
    out = []
    for i in range(0, len(blocks), batch):
        h = torch.as_tensor(blocks[i : i + batch].astype("f"), device=device)
        m = torch.as_tensor(mask[i : i + batch], device=device)
        out.append(net(h, m).cpu().numpy())
    return windows(p, np.concatenate(out), domain)


def fit(c):
    name = c["name"]
    dev = c["dev"]
    device = c["device"]
    key = c["key"]
    parts = c["parts"]
    if not set(parts) <= set(TRAIN) or dev not in ["valid", "cal"]:
        raise ValueError("wrong split")
    ensure([dev, *parts], key, device)
    # Cache host activations once; no gradients pass below the last block.
    features = []
    labels = []
    weights = []
    for p, weight in parts.items():
        xx = raw(p, key)
        yy = frame_targets(p)
        yy[:, :, 15] = masks(index(p))
        features.append(xx)
        labels.append(yy)
        weights.extend([weight] * len(xx))
    x = np.concatenate(features)
    q = np.concatenate(labels)
    weights = np.array(weights, dtype="f")[:, None]
    print(name, "training", x.shape, "validation", dev, flush=True)
    preds = []
    heads = []
    curves = []
    for seed in c["seeds"]:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = Model(key, c["drop"]).to(device)
        enc = [u for u in net.encoder.parameters() if u.requires_grad]
        params = [u for n, u in net.named_parameters() if not n.startswith("encoder.")]
        optimizer = torch.optim.AdamW(
            [dict(params=enc, lr=c["lr"]), dict(params=params, lr=0.0018)],
            weight_decay=0.015,
            foreach=False,
        )
        epochs = c["epochs"]
        bs = c["batch"]
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[c["lr"], 0.0018],
            epochs=epochs,
            steps_per_epoch=(len(x) + bs - 1) // bs,
            pct_start=0.14,
            div_factor=6,
            final_div_factor=25,
        )
        curve = []
        start = time.time()
        for epoch in range(1, epochs + 1):
            net.train()
            ids = rng.permutation(len(x))
            avg = torch.zeros((), device=device)
            for offset in range(0, len(ids), bs):
                j = ids[offset : offset + bs]
                h = torch.as_tensor(x[j].astype("f"), device=device)
                a = torch.as_tensor(q[j], device=device)
                w = torch.as_tensor(weights[j], device=device)
                optimizer.zero_grad(set_to_none=True)
                pred = net(h, a[:, :, 15])
                loss = objective(pred, a, w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, foreach=False)
                optimizer.step()
                schedule.step()
                avg += loss.detach() * len(j)
            value = float(avg.cpu()) / len(x)
            if not np.isfinite(value):
                raise ValueError("nonfinite gradient")
            print(
                name,
                seed,
                epoch,
                "loss",
                round(value, 5),
                "seconds",
                round(time.time() - start, 1),
                time.strftime("%T"),
                flush=True,
            )
            if epoch in (1, 3, 6, 10, epochs):
                z = evaluate(net, dev, key, c["domain"], device)
                stat = assess(dev, scalar(z), "broad")
                display(name + " development", stat)
                curve.append(dict(epoch=epoch, loss=value, stats=stat))
        path = f"{name}_{seed}.pt"
        torch.save(net.cpu().state_dict(), M / path)
        preds.append(z)
        curves.append(curve)
        heads.append(path)
        del net, optimizer, schedule
    f = np.mean(preds, axis=0)
    np.save(CACHE / dev / (name + "_values.npy"), f)
    np.save(CACHE / dev / (name + ".npy"), scalar(f))
    scores = assess(dev, scalar(f), "broad")
    save(
        dict(cfg=c, heads=heads, metrics=scores, curves=curves), RES / (name + ".json")
    )
    display(name, scores)


def apply(p, k, device):
    c = read(k)
    key = c["cfg"]["key"]
    ensure([p], key, device)
    net = Model(key, c["cfg"]["drop"])
    z = []
    for h in c["heads"]:
        net.load_state_dict(torch.load(M / h, map_location="cpu", weights_only=True))
        z.append(evaluate(net.to(device), p, key, c["cfg"]["domain"], device))
    y = np.mean(z, axis=0)
    np.save(CACHE / p / (k + "_values.npy"), y)
    np.save(CACHE / p / (k + ".npy"), scalar(y))
    return scalar(y)


PRESETS = {
    "vocal": ({"strong": 1.0}, "valid"),
    "blend": ({"strong": 1.0, "room": 0.44, "animal": 0.48}, "valid"),
    "room": ({"room": 1.0, "animal": 0.87, "extra": 0.25}, "cal"),
    "cross": ({"strong": 0.5, "room": 1.0, "animal": 0.85, "extra": 0.25}, "cal"),
    "small": ({"room": 1.0}, "cal"),
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=PRESETS)
    ap.add_argument("name")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--key", default="atst")
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--drop", type=float, default=0.27)
    ap.add_argument("--epochs", type=int, default=9)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1319])
    cmd = vars(ap.parse_args())
    parts, dev = PRESETS[cmd.pop("mode")]
    torch.set_num_threads(2)
    fit(dict(**cmd, parts=parts, dev=dev, domain=int(dev == "valid")))
