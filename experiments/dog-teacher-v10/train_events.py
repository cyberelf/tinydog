"""Optimize the whole-event loss. Negatives are mined only from unlabelled training time."""

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from events import DIM, EMB, STEP, SegmentNet, bounds, clips, peaks, pool_matrix
from frames import CACHE, ROOT
from safetensors.torch import save_file


@dataclass
class Example:
    x: np.ndarray
    pool: np.ndarray
    y: np.ndarray
    frame: np.ndarray
    weight: np.ndarray


def background(clip, events, rng, durations):
    gaps = []
    t = 0.0
    for a, b in events:
        if a - t >= 0.08:
            gaps.append((t, a))
        t = b
    if clip.duration - t >= 0.08:
        gaps.append((t, clip.duration))
    if not gaps:
        return []
    # Distractors near strong onsets, and high frozen dog scores in negative contexts.
    candidates = [
        (a, b) for a, b in peaks(clip) if all(a >= r or b <= l for l, r in events)
    ]
    s = clip.x[:, EMB : EMB + 46].astype("f")
    strength = np.maximum.reduce(
        (s[:, :8].max(1), s[:, 20:28].max(1), s[:, 40], s[:, 43])
    )
    for start, end in gaps:
        l, r = bounds((start, end), clip.n)
        center = np.clip((l + strength[l:r].argmax() + 0.5) * STEP, start, end)
        length = min(float(rng.choice(durations)), end - start)
        a = float(np.clip(center - length * 0.5, start, end - length))
        candidates.append((max(start, a), min(a + length, end)))
    ranked = sorted(
        candidates,
        key=lambda w: float(strength[slice(*bounds(w, clip.n))].max()),
        reverse=True,
    )
    negative = []

    def add(a, b):
        if b - a < 0.059 or any(
            min(b, v) - max(a, u) > 0.65 * min(b - a, v - u) for u, v in negative
        ):
            return
        assert all(a >= r - 1e-7 or b <= l + 1e-7 for l, r in events)
        negative.append((a, b))

    for a, b in ranked:
        add(a, b)
        if len(negative) >= 3:
            break
    for k in range(8 + len(events)):
        start, end = gaps[rng.integers(len(gaps))]
        length = min(float(rng.choice(durations)), end - start)
        a = start + rng.random() * max(0.0, end - start - length)
        add(a, min(a + length, end))
        if len(negative) >= 5 + len(events) // 2:
            break
    return negative


def examples(records, labels, seed):
    rng = np.random.default_rng(seed)
    durations = np.array([b - a for e in labels for a, b in e])
    out = []
    for clip, pos in zip(records, labels, strict=True):
        neg = background(clip, pos, rng, durations)
        spans = pos + neg
        if not spans:
            continue
        f = np.zeros(clip.n, "f")
        wt = np.ones(clip.n, "f")
        for a, b in pos:
            l, r = bounds((a, b), clip.n)
            f[l:r] = 1.0
            wt[l:r] = np.clip(2.0 * np.sqrt(0.55 / max(0.08, b - a)), 1, 4)
        targets = np.zeros(len(spans), "f")
        targets[: len(pos)] = 1
        pool = pool_matrix(spans, clip.n)
        assert np.allclose(pool[:, 0].sum(-1), 1, atol=1.0e-5)
        out.append(Example(clip.x, pool, targets, f, wt))
    assert sum(e.y.sum() for e in out) == len(durations)
    return out


def batches(data, device):
    groups = {}
    for e in data:
        size = next(
            (t for t in (96, 160, 250, 384, 512, 768, 1024, 1536) if len(e.x) <= t),
            len(e.x),
        )
        groups.setdefault(size, []).append(e)
    storage = []
    for size, group in groups.items():
        count = len(group)
        limit = max(len(e.y) for e in group)
        x = np.zeros((count, size, DIM), "f2")
        pool = np.zeros((count, limit, 6, size), "f")
        event = np.full((count, limit), -1.0, "f")
        frames = np.zeros((count, size), "f")
        fw = np.zeros_like(frames)
        for i, e in enumerate(group):
            n = len(e.x)
            x[i, :n] = e.x
            pool[i, : len(e.y), :, :n] = e.pool
            event[i, : len(e.y)] = e.y
            frames[i, :n] = e.frame
            fw[i, :n] = e.weight
        storage.append(
            (
                max(4, min(48, 7300 // size)),
                [torch.from_numpy(a).to(device) for a in (x, pool, event, frames, fw)],
            )
        )
    return storage


def fit(part, records, labels, device, seed, epochs):
    began = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = examples(records, labels, seed)
    logs = {
        "training_partition": part,
        "seed": seed,
        "files": len(data),
        "segments": sum(len(e.y) for e in data),
        "positives": int(sum(e.y.sum() for e in data)),
        "epochs": [],
    }
    print("train", part, seed, logs["segments"], logs["positives"], flush=True)
    net = SegmentNet()
    # Statistics use training frames only.
    subsample = np.concatenate([e.x[::11] for e in data]).astype("f")
    net.mu.copy_(torch.from_numpy(subsample.mean(0)))
    net.std.copy_(torch.from_numpy(subsample.std(0).clip(0.025)))
    net.to(device)
    batch = batches(data, device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.015)
    steps = sum((len(t[0]) + n - 1) // n for n, t in batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.00145, total_steps=epochs * steps, pct_start=0.16
    )
    pw = min(
        3.5, float((logs["segments"] - logs["positives"]) / logs["positives"]) ** 0.5
    )
    for epoch in range(epochs):
        net.train()
        queue = []
        for i, (size, z) in enumerate(batch):
            ids = rng.permutation(len(z[0]))
            for s in range(0, len(ids), size):
                queue.append((i, ids[s : s + size]))
        rng.shuffle(queue)
        meters = []
        for i, ids in queue:
            ix = torch.as_tensor(ids, device=device, dtype=torch.long)
            x, p, y, f, fw = [a.index_select(0, ix) for a in batch[i][1]]
            hidden, loc = net.encode(x.float(), (fw > 0).float().unsqueeze(-1))
            pred = net.segments(hidden, p)
            w = (y >= 0).float() * (1 + (pw - 1) * y.clamp_min(0))
            seg = (
                F.binary_cross_entropy_with_logits(
                    pred, y.clamp_min(0), reduction="none"
                )
                * w
            ).sum() / w.sum()
            dense = (
                F.binary_cross_entropy_with_logits(loc, f, reduction="none") * fw
            ).sum() / fw.sum()
            loss = seg + 0.65 * dense
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            meters.append(torch.stack([seg.detach(), dense.detach()]))
        a, b = torch.stack(meters).mean(0).cpu().numpy()
        if not np.isfinite(a + b):
            raise ValueError("bad loss")
        logs["epochs"].append([float(a), float(b)])
        if epoch in (0, 3, 7, epochs - 1):
            print(
                part,
                seed,
                epoch + 1,
                round(float(a), 4),
                round(float(b), 4),
                round(time.time() - began, 1),
                flush=True,
            )
    name = part + "_" + str(seed)
    save_file(net.cpu().state_dict(), str(ROOT / "models" / (name + ".safetensors")))
    (ROOT / "results" / (name + ".json")).write_text(json.dumps(logs, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=["room", "strong"])
    a.add_argument("--device", default="cpu")
    a.add_argument("--seeds", nargs="+", type=int, default=[101, 103, 107])
    a.add_argument("--epochs", type=int, default=15)
    cfg = a.parse_args()
    torch.set_num_threads(4)
    items = list(clips(cfg.part))
    gold = json.loads((CACHE / cfg.part / "targets.json").read_text())
    for seed in cfg.seeds:
        fit(cfg.part, items, gold, cfg.device, seed, cfg.epochs)
        if cfg.device == "mps":
            torch.mps.empty_cache()
