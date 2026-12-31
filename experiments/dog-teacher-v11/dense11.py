"""Predict every feasible 1 s interval on a 40 ms grid, with an auxiliary activity task.

Training intervals come only from training spans. Evaluation still uses the
unmodified 500 ms hop without access to spans.
"""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE, index
from learning import DEV, ROOT, cert, display, save, stats, training_truth
from sequence11 import Residual
from tables11 import maps
from torch import nn
from torch.nn import functional as F


def channels(part, kinds):
    base = CACHE / part
    if not {"tag", "repr", "wide", "mobile", "cp", "canine"}.issuperset(kinds):
        raise ValueError(kinds)
    at, pa = maps(part, ["atst", "passt"])
    out = []
    if "repr" in kinds:
        out += [at[:, :768], pa[:, :768]]
    if "tag" in kinds:
        out += [at[:, 768:], pa[:, 768:]]
    if "wide" in kinds:
        out += maps(part, ["asbeats", "m2d", "asit"])
    if "mobile" in kinds:
        out += maps(part, ["mn10", "mn40"])
    if "cp" in kinds:
        out += [v[:, :3] for v in maps(part, ["cp_atst", "cp_passt", "cp_beats"])]
    if "canine" in kinds:
        out += maps(part, ["canine"])
    energy = np.fromfile(base / "energy.bin", dtype="f").reshape(-1, 4)
    feats = []
    for _, _, a, b in index(part)["files"]:
        z = energy[a:b]
        db = z.mean(1)
        lo, hi = np.percentile(db, [15, 90])
        feats.append(
            np.column_stack(
                [
                    z,
                    db - lo,
                    db - hi,
                    np.diff(db, prepend=db[0]),
                    np.diff(db, append=db[-1]),
                ]
            )
        )
    out.append(np.concatenate(feats).astype("f2"))
    return np.column_stack(out)


def grid_labels(files, rows):
    output = []
    for (_, length, a, b), rec in zip(files, rows, strict=True):
        # Frame centers t, window starts t-0.5. Endpoints use integer sample indices.
        n = b - a
        f = np.arange(n) * 640 + 320
        center = np.clip(f, 0, length - 1)
        start = (np.arange(n) - 12) * 640
        valid = (start >= 0) & (start + 16000 <= length)
        if n <= 25:
            valid[n // 2] = True
            start[:] = 0
        vad = np.zeros(n, bool)
        win = vad.copy()
        for u, v in rec["broad"]:
            left = round(16000 * u)
            right = round(16000 * v)
            vad |= (center >= left) & (center < right)
            win |= (start + 16000 > left) & (start < right)
        output.append(np.column_stack([vad, win, valid]))
    return np.vstack(output).astype("f")


def read(part, kinds, train):
    files = index(part)["files"]
    x = channels(part, kinds)
    if train:
        cert("dense", [part])
        rows = json.loads((CACHE / part / "supervision.json").read_text())
        y = grid_labels(files, rows)
    else:
        y = None
    return x, files, y


def norm(x):
    m = np.zeros(x.shape[1], dtype="d")
    v = m.copy()
    for k in range(0, len(x), 2048):
        a = x[k : k + 2048].astype("f")
        m += a.sum(0)
        v += np.einsum("ij,ij->j", a, a)
    m /= len(x)
    return m.astype("f"), np.sqrt(np.maximum(v / len(x) - m * m, 0.0004)).astype("f")


def normalize(x, m, s):
    for k in range(0, len(x), 2048):
        z = x[k : k + 2048]
        z[:] = np.clip((z.astype("f") - m) / s, -7, 7)


class IntervalNet(nn.Module):
    def __init__(self, d, emb=0, width=64, dilations=(1, 2, 4, 8), drop=0.23):
        super().__init__()
        self.emb_dim = emb
        h = width // 2 if emb else 0

        def branch(dim, size, p):
            return nn.Sequential(nn.Dropout1d(p), nn.Conv1d(dim, size, 1), nn.GELU())

        if emb:
            self.emb = branch(emb, h, drop + 0.09)
        self.tags = branch(d - emb, width - h, drop * 0.7)
        self.blocks = nn.ModuleList(Residual(width, k, drop) for k in dilations)
        self.ln = nn.LayerNorm(width)
        self.vad = nn.Linear(width, 1)
        self.win = nn.Sequential(
            nn.Linear(width * 4, width),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(width, 1),
        )
        self.pool = nn.Linear(2, 1)

    def forward(self, x, mask):
        q = x.transpose(1, 2)
        z = self.tags(q[:, self.emb_dim :])
        if self.emb_dim:
            z = torch.cat([self.emb(q[:, : self.emb_dim]), z], dim=1)
        m = mask[:, :, None]
        z = z.transpose(1, 2) * m
        for block in self.blocks:
            z = block(z, m)
        h = self.ln(z) * m
        f = self.vad(h).squeeze(-1)
        global_mean = h.sum(1, keepdim=True) / m.sum(1, keepdim=True)
        q = h.transpose(1, 2)
        local = F.avg_pool1d(q, 25, 1, 12).transpose(1, 2)
        peak = F.max_pool1d(q, 25, 1, 12).transpose(1, 2)
        x = torch.cat([h, local, peak, global_mean.expand_as(h)], dim=-1)
        w = self.win(x).squeeze(-1)
        p = f.masked_fill(~mask, -18)
        mx = F.max_pool1d(p[:, None], 25, 1, 12).squeeze(1)
        avg = F.avg_pool1d((p * mask)[:, None], 25, 1, 12).squeeze(1)
        return torch.stack([f, w, mx, 0.8 * mx + 0.2 * avg], dim=-1)


def criterion(o, y, mask):
    vad, win, valid = y.unbind(-1)

    def loss(logits, target, weight):
        return (
            F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            * weight
        ).sum() / weight.sum().clamp(min=1)

    return (
        0.45 * loss(o[:, :, 0], vad, mask)
        + 0.75 * loss(o[:, :, 1], win, valid)
        + 0.35 * loss(o[:, :, 3], win, valid)
    )


def minibatch(xs, files, labels, ids, device):
    rows = [files[i] for i in ids]
    left, right = np.array([r[2:] for r in rows]).T
    lens = right - left
    width = max(32, ((max(lens) + 31) // 32) * 32)
    mask = np.arange(width)[None, :] < lens[:, None]
    t = np.minimum(left[:, None] + np.arange(width), right[:, None] - 1)
    x = torch.from_numpy(xs[t]).to(device=device, dtype=torch.float32)
    m = torch.from_numpy(mask).to(device)
    y = (
        None
        if labels is None
        else torch.from_numpy(labels[t] * mask[:, :, None]).to(device)
    )
    return x, m, y


def batches(files, size, rng=None):
    order = np.argsort([b - a for _, _, a, b in files])
    if rng is not None:
        for i in range(0, len(order), size * 6):
            rng.shuffle(order[i : i + size * 6])
    chunks = [order[i : i + size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def readout(v, n):
    if len(v) < 25:
        return v[[len(v) // 2], 1:]
    # One second = 25 frame widths. Odd half-second steps lie halfway
    # between two neighboring 40 ms decisions.
    k = np.arange(max(1, n // 8000 - 1)) * 12.5 + 12
    u = np.floor(k).astype(int)
    a = np.minimum(u + 1, len(v) - 1)
    wt = (k - u).astype("f")[:, None]
    return (1 - wt) * v[u, 1:] + wt * v[a, 1:]


@torch.inference_mode()
def predict_data(model, x, files, device):
    model.eval()
    z = [None] * len(files)
    for ids in batches(files, 32):
        h, m, _ = minibatch(x, files, None, ids, device)
        scores = model(h, m).cpu().numpy()
        for i, o in zip(ids, scores, strict=True):
            _, n, a, b = files[i]
            z[i] = readout(o[: b - a], n)
    return np.concatenate(z)


def combined(z):
    return 0.6 * z[:, 0] + 0.4 * z[:, 2]


def fit(cfg, device):
    key = cfg["name"]
    part = cfg["part"]
    dev = cfg["dev"]
    kinds = cfg["kinds"]
    cert(key, [part])
    if dev not in DEV:
        raise ValueError(dev)
    x, files, y = read(part, kinds, True)
    xv, vfiles, _ = read(dev, kinds, False)
    truth = training_truth(dev)
    print(
        key,
        x.shape,
        "training intervals",
        int(y[:, 2].sum()),
        "positive",
        int((y[:, 1] * y[:, 2]).sum()),
        flush=True,
    )
    mu, sd = norm(x)
    normalize(x, mu, sd)
    normalize(xv, mu, sd)
    models = []
    preds = []
    args = dict(
        d=x.shape[1],
        emb=1536 if "repr" in kinds else 0,
        width=cfg.get("width", 64),
        drop=cfg.get("drop", 0.23),
        dilations=cfg.get("dilations", [1, 2, 4, 8]),
    )
    for seed in cfg.get("seeds", [1111, 1117, 1123]):
        t = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = IntervalNet(**args).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
        epochs = cfg.get("epochs", 20)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
        snaps = []
        for ep in range(1, epochs + 1):
            model.train()
            for ids in batches(files, cfg.get("batch", 32), rng):
                h, m, tgt = minibatch(x, files, y, ids, device)
                out = model(h, m)
                v = criterion(out, tgt, m)
                opt.zero_grad(set_to_none=True)
                v.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
            sched.step()
            if ep in [1, epochs // 2, epochs * 3 // 4, epochs]:
                if ep > 1:
                    snaps.append(
                        {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    )
                if not preds:
                    raw = predict_data(model, xv, vfiles, device)
                    display(
                        f"{key} {seed}:{ep} {time.time() - t:.1f}s",
                        stats(combined(raw), truth),
                    )
        state = {k: torch.stack([p[k] for p in snaps]).mean(0) for k in snaps[0]}
        model.load_state_dict(state)
        pred = predict_data(model, xv, vfiles, device)
        preds.append(pred)
        name = f"{key}_{seed}.pt"
        torch.save(
            dict(
                config=args,
                weights=state,
                mu=torch.from_numpy(mu),
                sd=torch.from_numpy(sd),
            ),
            ROOT / "models" / name,
        )
        models.append(name)
        z = np.mean(preds, axis=0)
        display(f"{key} {seed} {time.time() - t:.1f}s", stats(combined(z), truth))
    np.save(CACHE / dev / (key + ".npy"), z)
    choices = {
        "primary": combined(z),
        "direct": z[:, 0],
        "frame_peak": z[:, 1],
        "frame_smooth": z[:, 2],
    }
    save(
        dict(
            cfg=cfg,
            heads=models,
            metrics={k: stats(v, truth) for k, v in choices.items()},
        ),
        ROOT / "results" / (key + ".json"),
    )


def infer(part, cfg, device):
    x, files, _ = read(part, cfg["cfg"]["kinds"], False)
    predictions = []
    for i, name in enumerate(cfg["heads"]):
        ck = torch.load(ROOT / "models" / name, weights_only=True, map_location="cpu")
        if i == 0:
            mu = ck["mu"]
            sd = ck["sd"]
            normalize(x, mu.numpy(), sd.numpy())
        else:
            assert torch.equal(mu, ck["mu"]) and torch.equal(sd, ck["sd"])
        m = IntervalNet(**ck["config"])
        m.load_state_dict(ck["weights"])
        predictions.append(predict_data(m.to(device), x, files, device))
    return np.mean(predictions, axis=0)


def config(part, kind):
    props = {
        "bare": ["tag", "wide"],
        "embed": ["repr", "tag", "wide"],
        "all": ["tag", "wide", "mobile", "cp"],
        "complete": ["repr", "tag", "wide", "mobile", "cp"],
        "simple": ["tag", "mobile", "cp"],
    }
    return dict(
        name="dense_" + part + "_" + kind,
        part=part,
        dev="valid" if part == "strong" else "cal",
        kinds=props[kind],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("kinds", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for k in a.kinds:
        fit(config(a.part, k), a.device)
