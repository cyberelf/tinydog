"""Train only the small heads on top of frozen encoders; no hold-out scores in selection."""

import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import M, R, dump
from head import Temporal, aligned, predict
from metrics import choose, desc
from prep import metadata
from safetensors.torch import save_file
from targets import refs


def feats(enc, k):
    return np.load(enc + "_" + k + ".npy", mmap_mode="r")


def data(enc, sets):
    md = {k: metadata(k) for k in sets}
    n = sum(len(m["paths"]) for m in md.values())
    a = feats(enc, sets[0])
    x = torch.empty((n, 250, a.shape[2]), dtype=torch.float16)
    ix = []
    lab = []
    lengths = []
    groups = {}
    offset = start = 0
    for k, d in md.items():
        b = feats(enc, k)
        assert len(b) == len(d["paths"])
        x[offset : offset + len(b)].numpy()[:] = b
        ix.append(d["ix"] + np.array([offset, 0, 0]))
        lab.append(d["frames"])
        lengths.append(d["lengths"])
        groups[k] = np.arange(start, start + len(d["ix"]))
        start += len(d["ix"])
        offset += len(b)
    return x, np.concatenate(ix), np.concatenate(lab), np.concatenate(lengths), groups


def labels(fr):
    t = torch.tensor(fr, dtype=torch.float32)

    def sub(n):
        a = t.view(len(t), n, -1)
        return 0.75 * a.amax(2) + 0.25 * a.mean(2)

    y = t.amax(1)
    return y, sub(25), torch.cat([sub(4), sub(2), y[:, None], y[:, None]], 1)


def quality(m):
    return (
        0.50 * m["balanced"]
        + 0.20 * m["best_f1"]
        + 0.25 * m["ap"]
        + 0.05 * m["p_at_r90"]
    )


def fit(enc, kind, d, dev, seed=115, epochs=10, steps=90):
    name = enc + "_" + kind
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, ix, labs, lengths, groups = d
    val, vmeta, vy = dev
    y, t, sub = labels(labs)
    model = Temporal(x.shape[-1], kind)
    # Deterministic train-only sample for per-feature scaling.
    stats = x[: min(1508, len(x)), ::19].float().flatten(0, 1)
    model.mean.copy_(stats.mean(0))
    model.inv.copy_(1 / stats.std(0).clamp_min(0.01))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.003,
        total_steps=epochs * steps,
        pct_start=0.12,
        div_factor=6,
        final_div_factor=10,
    )
    short = groups["train"][
        (labs[groups["train"]].sum(1) > 0) & (labs[groups["train"]].sum(1) <= 30)
    ]
    groups["short"] = short
    groups["room_pos"] = groups["room"][labs[groups["room"]].max(1) > 0]
    plan = {"train": 64, "room": 24, "room_pos": 8}
    if kind == "target":
        plan = {
            "train": 38,
            "room": 15,
            "room_pos": 6,
            "short": 8,
            "gain": 8,
            "mix": 10,
            "cats": 5,
            "extra": 6,
        }
    if kind == "offset":
        plan = {
            "train": 18,
            "trainshift": 35,
            "trainedge": 15,
            "room": 10,
            "roomshift": 13,
            "roomedge": 5,
        }
    if kind == "bark":
        plan = {"train": 65, "short": 10, "room": 7, "gain": 7, "mix": 5, "cats": 2}
    if kind == "home":
        plan = {
            "train": 21,
            "room": 40,
            "room_pos": 10,
            "short": 5,
            "gain": 3,
            "mix": 7,
            "cats": 4,
            "extra": 6,
        }
    hist = []
    best = -1
    tic = time.time()
    for e in range(1, epochs + 1):
        model.train()
        for _ in range(steps):
            a = np.concatenate([rng.choice(groups[k], n) for k, n in plan.items()])
            b, mask = aligned(x, ix[a], lengths)
            score, q, aux = model(b, mask)
            loss = F.binary_cross_entropy_with_logits(
                score, y[a]
            ) + 0.58 * F.binary_cross_entropy_with_logits(q, t[a])
            if aux is not None:
                loss = loss + 0.45 * F.binary_cross_entropy_with_logits(aux, sub[a])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
        model.eval()
        z = predict(model, val, vmeta["ix"], vmeta["lengths"])
        m = choose(z, vy)
        score = quality(m)
        hist.append({"epoch": e, "quality": score, **m})
        if score > best:
            best = score
            save_file(model.state_dict(), str(M / (name + ".safetensors")))
            np.save(name + "_dev.npy", z)
        print(
            name, e, desc(m), f"{m['ap']:.4f}", round(time.time() - tic, 1), flush=True
        )
    dump(R / (name + "_history.json"), hist)


if __name__ == "__main__":
    torch.set_num_threads(3)
    enc = sys.argv[1]
    kinds = sys.argv[2:] or ["plain", "multi", "target", "bark", "home"]
    sets = ["train", "room"]
    if any(k not in ("plain", "multi") for k in kinds):
        sets += ["gain", "mix", "cats", "extra"]
    v = (
        torch.tensor(np.array(feats(enc, "valid"))),
        metadata("valid"),
        refs("valid")[0],
    )
    d = data(enc, sets)
    for k in kinds:
        fit(enc, k, d, v)
