"""Supervise activity, individual boundaries and shifted 1 s decisions simultaneously.

The encoder inputs are generic AudioSet and DCASE acoustic representations.
Only training recordings can produce supervision. Frames outside the actual
signal are masked independently before every time-domain operation.
"""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE, index
from dense11 import batches, grid_labels, norm, normalize, readout
from fit12 import RES, M, read
from learning import display, save, stats, training_truth
from representation12 import tracks
from tables11 import maps
from torch import nn
from torch.nn import functional as F


def inputs(part, keys):
    files = index(part)["files"]
    arrays = []
    widths = []
    for k in keys:
        if k == "tags":
            # Avoid loading embeddings if the paired classification output is available.
            x, y = maps(part, ["atst", "passt"])
            q = [x[:, 768:], y[:, 768:], *maps(part, ["asbeats", "asit", "m2d"])]
            q += [u[:, :3] for u in maps(part, ["cp_atst", "cp_passt", "cp_beats"])]
            q += maps(part, ["mn10", "mn40"])
            energy = np.fromfile(CACHE / part / "energy.bin", dtype="f").reshape(-1, 4)
            db = energy.mean(1)
            z = np.zeros((len(db), 3), "f")
            for _, samples, a, b in files:
                v = db[a:b]
                z[a:b, 0] = v - v.mean()
                z[a:b, 1] = v - v.max()
                z[a:b, 2] = np.diff(v, prepend=v[0])
            arr = np.column_stack([*q, energy, z]).astype("f2")
        elif k in ("atst", "passt"):
            arr = maps(part, [k])[0][:, :768]
        else:
            arr = tracks(part, k)
        widths.append(arr.shape[1])
        arrays.append(arr)
    x = np.column_stack(arrays)
    assert len(x) == files[-1][3]
    return x, files, widths


def labels(p, files):
    if p not in ("strong", "room", "animal", "extra"):
        raise ValueError(p)
    meta = json.loads((CACHE / p / "supervision.json").read_text())
    base = grid_labels(files, meta)
    out = np.zeros((len(base), 5), "f")
    for (_, n, a, b), r in zip(files, meta, strict=True):
        center = np.arange(b - a) * 0.04 + 0.02
        q = out[a:b]
        for i, j in r["broad"]:
            for pos, k in [(i, 0), (j, 1)]:
                q[:, k] = np.maximum(
                    q[:, k], np.exp(-0.5 * ((center - pos) / 0.064) ** 2)
                )
            q[:, 2] = np.maximum(q[:, 2], (i < center + 0.25) & (j > center - 0.25))
            q[:, 3] = np.maximum(
                q[:, 3],
                np.minimum(
                    np.maximum(
                        0, np.minimum(j, center + 0.5) - np.maximum(i, center - 0.5)
                    )
                    / 0.15,
                    1,
                ),
            )
        q[:, 4] = bool(r["broad"])
    return np.column_stack([base, out])


class Cell(nn.Module):
    def __init__(self, h, d, drop):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.local = nn.Conv1d(h, 2 * h, 3, padding=d, dilation=d)
        self.linear = nn.Linear(h, h)
        self.drop = nn.Dropout(drop)

    def forward(self, x, m):
        y = self.local((self.norm(x) * m).transpose(1, 2)).transpose(1, 2)
        return x + self.linear(self.drop(F.glu(y, dim=-1))) * m


class Locator(nn.Module):
    def __init__(self, widths, dim=96, dilations=(1, 2, 4, 8, 1), drop=0.26):
        super().__init__()
        self.widths = widths
        self.paths = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(k, 48), nn.LayerNorm(48), nn.GELU())
                for k in widths
            ]
        )
        self.noise = nn.Dropout1d(drop)
        self.start = nn.Linear(48 * len(widths), dim)
        self.net = nn.ModuleList([Cell(dim, d, drop) for d in dilations])
        self.final = nn.LayerNorm(dim)
        self.local = nn.Linear(dim, 4)
        self.global_score = nn.Sequential(
            nn.Linear(2 * dim, 48), nn.GELU(), nn.Linear(48, 1)
        )
        self.time = nn.Sequential(
            nn.Linear(4 * dim + 6, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, 2)
        )

    def forward(self, x, valid):
        m = valid.unsqueeze(-1)
        z = self.noise(x.transpose(1, 2)).transpose(1, 2)
        v = torch.cat(
            [a(u) for a, u in zip(self.paths, z.split(self.widths, -1), strict=True)],
            -1,
        )
        h = self.start(v) * m
        for b in self.net:
            h = b(h, m)
        h = self.final(h) * m
        frame = self.local(h)
        gmean = h.sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        peak = h.masked_fill(~m, -1e3).amax(1, keepdim=True)
        present = self.global_score(torch.cat([gmean, peak], dim=-1)).expand_as(
            frame[:, :, :1]
        )
        local_mean = F.avg_pool1d(h.transpose(1, 2), 25, 1, 12).transpose(1, 2)
        stack = torch.cat([h, frame], dim=-1).masked_fill(~m, -15)
        pool = F.max_pool1d(stack.transpose(1, 2), 25, 1, 12).transpose(1, 2)
        left = F.pad(frame[:, :, :1].transpose(1, 2), (12, 0))[
            :, :, : h.size(1)
        ].transpose(1, 2)
        right = F.pad(frame[:, :, :1].transpose(1, 2), (0, 12))[:, :, 12:].transpose(
            1, 2
        )
        win = self.time(
            torch.cat([h, local_mean, gmean.expand_as(h), pool, left, right], dim=-1)
        )
        return torch.cat([frame, win, present, pool[:, :, -4:-3]], dim=-1)


def criterion(z, y, valid):
    frame, window, keep, on, off, half, coverage, present = y.unbind(-1)

    def loss(x, y, weight):
        return (
            F.binary_cross_entropy_with_logits(x, y, reduction="none") * weight
        ).sum() / weight.sum().clamp(min=1)

    f, a, b, h, w, c, g, p = z.unbind(-1)
    return (
        0.45 * loss(f, frame, valid)
        + 0.15 * loss(a, on, valid * (1 + on * 2))
        + 0.15 * loss(b, off, valid * (1 + off * 2))
        + 0.25 * loss(h, half, valid)
        + 0.8 * loss(w, window, keep)
        + 0.16 * loss(c, coverage, keep)
        + 0.12 * loss(g, present, valid)
        + 0.22 * loss(p, window, keep)
    )


def prepare(x, files, y, device):
    left = np.array([k[2] for k in files])
    n = np.array([k[3] - k[2] for k in files])
    return (
        torch.from_numpy(x).to(device),
        left,
        n,
        None if y is None else torch.from_numpy(y).to(device),
    )


def chunks(data, rng, bs=48, width=256):
    x, left, n, y = data
    bins = []
    for i, size in enumerate(n):
        if size <= width:
            bins.append((left[i], size))
        else:
            count = int(np.ceil(size / (width - 32)))
            bounds = np.linspace(0, size - width, count, dtype=int)
            for j, t in enumerate(bounds):
                if j > 0 and j + 1 < count:
                    t += rng.integers(-10, 11)
                bins.append((left[i] + t, width))
    order = rng.permutation(len(bins))
    bins = np.array(bins)[order]
    for j in range(0, len(bins), bs):
        a, size = bins[j : j + bs].T
        valid = np.arange(width)[None, :] < size[:, None]
        t = np.minimum(a[:, None] + np.arange(width), a[:, None] + size[:, None] - 1)
        m = torch.from_numpy(valid).to(x.device)
        ix = torch.from_numpy(t).to(x.device)
        yield x[ix].float(), m, y[ix] * m.unsqueeze(-1)


@torch.inference_mode()
def evaluate(net, data, files):
    net.eval()
    x, left, n, _ = data
    ret = [None] * len(files)
    for ids in batches(files, 32):
        a = left[ids]
        size = n[ids]
        width = max(32, ((max(size) + 31) // 32) * 32)
        valid = np.arange(width)[None, :] < size[:, None]
        t = np.minimum(a[:, None] + np.arange(width), a[:, None] + size[:, None] - 1)
        z = (
            net(
                x[torch.from_numpy(t).to(x.device)].float(),
                torch.from_numpy(valid).to(x.device),
            )
            .cpu()
            .numpy()
        )
        for i, v in zip(ids, z, strict=True):
            # Keep one margin per time decision, including 0.5s starts between dense frames.
            o = v[: n[i]][:, [0, 4, 5, 7, 6]]
            ret[i] = readout(o, files[i][1])
    return np.concatenate(ret)


def combined(v):
    return 0.68 * v[:, 0] + 0.11 * v[:, 1] + 0.21 * v[:, 2]


def fit(part, name, keys, device, seeds, epochs=25):
    if part not in ("strong", "room"):
        raise ValueError(part)
    dev = dict(strong="valid", room="cal")[part]
    x, files, widths = inputs(part, keys)
    v, items, vd = inputs(dev, keys)
    assert widths == vd
    y = labels(part, files)
    gold = training_truth(dev)
    mu, sd = norm(x)
    normalize(x, mu, sd)
    normalize(v, mu, sd)
    train = prepare(x, files, y, device)
    val = prepare(v, items, None, device)
    del x, v, y
    print(time.strftime("%T"), name, widths, flush=True)
    preds = []
    paths = []
    for seed in seeds:
        t = time.time()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = Locator(widths).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00009)
        avg = []
        for ep in range(epochs):
            net.train()
            total = 0
            for f, m, tgt in chunks(train, rng):
                opt.zero_grad(set_to_none=True)
                loss = criterion(net(f, m), tgt, m)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                total = total + loss.detach()
            sched.step()
            if not np.isfinite(total.item()):
                raise ValueError("loss")
            if (ep + 1) % 5 == 0 or ep == 0:
                vv = evaluate(net, val, items)
                display(
                    f"{name} {seed} {ep + 1} {time.time() - t:.0f}s",
                    stats(combined(vv), gold),
                )
            if ep >= int(epochs * 0.6) and (ep % 2 == 0 or ep == epochs - 1):
                avg.append(
                    {k: z.detach().cpu().clone() for k, z in net.state_dict().items()}
                )
        state = {k: torch.stack([s[k] for s in avg]).mean(0) for k in avg[0]}
        net.load_state_dict(state)
        pred = evaluate(net, val, items)
        preds.append(pred)
        paths.append(name + "_" + str(seed) + ".pt")
        torch.save(
            dict(
                state=state,
                mu=torch.from_numpy(mu),
                sd=torch.from_numpy(sd),
                widths=widths,
            ),
            M / paths[-1],
        )
        display(name + " SWA " + str(seed), stats(combined(np.mean(preds, 0)), gold))
    vv = np.mean(preds, 0)
    np.save(CACHE / dev / (name + ".npy"), combined(vv))
    np.save(CACHE / dev / (name + "_heads.npy"), vv)
    save(
        dict(
            cfg=dict(keys=keys, train=part, seeds=seeds, epochs=epochs),
            heads=paths,
            metrics=stats(combined(vv), gold),
        ),
        RES / (name + ".json"),
    )


def predict(part, name, device):
    path = CACHE / part / (name + ".npy")
    if path.exists():
        return np.load(path)
    conf = read(name)
    x, files, widths = inputs(part, conf["cfg"]["keys"])
    pred = []
    for j, fn in enumerate(conf["heads"]):
        h = torch.load(M / fn, map_location="cpu", weights_only=True)
        assert h["widths"] == widths
        if j == 0:
            normalize(x, h["mu"].numpy(), h["sd"].numpy())
            data = prepare(x, files, None, device)
        net = Locator(widths)
        net.load_state_dict(h["state"])
        pred.append(evaluate(net.to(device), data, files))
    result = combined(np.mean(pred, 0))
    np.save(path, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("name")
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1223, 1229, 1231])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    fit(args.part, args.name, args.keys, args.device, args.seeds, args.epochs)
