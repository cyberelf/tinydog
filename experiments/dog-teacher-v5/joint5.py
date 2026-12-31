"""A complementary model to localize voice using both encoders and 10 ms mel frames."""

import time
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import M, R, dump
from front5 import ENCODERS, path
from learn5 import dense, quality
from prep import metadata, pcm
from safetensors.torch import load_file, save_file
from targets import refs
from torch import nn
from torchaudio.compliance.kaldi import get_mel_banks


@lru_cache
def melbank():
    return get_mel_banks(64, 512, 16000, 50.0, 7800.0, 100.0, -500.0, 1.0)[
        0
    ], torch.hann_window(400)


def local_mel(w):
    f, win = melbank()
    # Each 10 ms hop has its centre at 5, 15, ... ms.
    a = torch.tensor(w, dtype=torch.float32)
    a = F.pad(a, (120, 120)).unfold(1, 400, 160)
    z = (
        (torch.fft.rfft(a * win, n=512).abs().square()[:, :, :256] @ f.T)
        .clamp_min(1e-9)
        .log()
    )
    hi = z.amax((1, 2), keepdim=True)
    return ((z - hi + 8) / 5).clamp(-2.5, 2.5).reshape(len(w), 250, 256)


def pack(a, b, w):
    features = []
    for x in [a, b]:
        for h in (x[:, :250], x[:, -250:]):
            features.append(
                F.layer_norm(torch.tensor(h, dtype=torch.float32), (768,)).clamp(-5, 5)
            )
    return torch.cat([*features, local_mel(w)], 2).half()


def inputs(part):
    x = [np.load(path(k, part), mmap_mode="r") for k in ENCODERS]
    w = pcm(part)
    out = torch.empty((len(w), 250, 3328), dtype=torch.float16)
    for i in range(0, len(w), 32):
        out[i : i + 32] = pack(*[v[i : i + 32] for v in x], w[i : i + 32])
        if not i % 320:
            print("cache", part, i, len(w), time.strftime("%T"), flush=True)
    del x, w
    return out


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = nn.Conv1d(64, 64, 3, dilation=dilation, padding=dilation)
        self.norm = nn.LayerNorm(64)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.silu(self.norm(h)))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.acoustic = nn.Sequential(
            nn.Linear(128, 40), nn.LayerNorm(40), nn.SiLU(), nn.Linear(40, 64)
        )
        self.proj = nn.Linear(3072, 96)
        self.split = nn.Sequential(
            nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.22), nn.Linear(96, 128)
        )
        self.body = nn.Sequential(Residual(1), Residual(3), Residual(8))
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.22), nn.Linear(64, 1))
        self.window = nn.Sequential(
            nn.Linear(128, 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    def forward(self, x, step=25):
        a = x[:, :, :3072].float()
        if self.training:
            a = a * F.dropout(torch.ones_like(a[:, :1]), 0.35, True)
        z = self.split(self.proj(a)).reshape(len(x), 500, 64)
        m = self.acoustic(x[:, :, 3072:].float().reshape(len(x), 500, 128))
        h = self.body(z + m)
        y = self.out(h).squeeze(2)
        v = h.transpose(1, 2)
        u = torch.cat(
            [F.avg_pool1d(v, 50, step), F.max_pool1d(v, 50, step)], 1
        ).transpose(1, 2)
        reg = self.window(u).squeeze(-1)
        frames = y.unfold(1, 50, step)
        return 0.72 * frames.amax(-1) + 0.08 * frames.mean(-1) + 0.2 * reg, y, reg


def load_joint():
    m = Joint()
    m.load_state_dict(load_file(str(M / "joint.safetensors")))
    return m.eval()


def loss(out, target):
    z, raw, reg = out
    y, valid = target[:, 76:].split(500, 1)
    win = y.unfold(1, 50, 5)
    yes = (win.amax(-1) > 0).float()
    mask = valid.unfold(1, 50, 5).amin(-1)
    # Additional shifted training windows. Only windows covered by actual dense targets count.
    assert torch.equal(yes[:, ::5] * target[:, 19:38], target[:, :19])

    def avg(x, w):
        return (x * w).sum() / w.sum().clamp_min(1)

    def bce(x, y):
        return F.binary_cross_entropy_with_logits(x, y, reduction="none")

    short = yes * (win.mean(-1) <= 0.20).float()
    dy = yes[:, 5:] - yes[:, :-5]
    diff = z[:, 5:] - z[:, :-5]
    pair = avg(F.softplus(1.0 - dy * diff), dy.abs() * mask[:, 5:] * mask[:, :-5])
    return (
        avg(bce(z, yes) + 0.12 * bce(reg, yes), mask * (1 + 0.50 * short))
        + 0.15 * pair
        + 0.55 * avg(bce(raw, y), valid)
    )


def main():
    torch.set_num_threads(3)
    torch.manual_seed(1712)
    rng = np.random.default_rng(1712)
    vx = inputs("valid")
    ix = metadata("valid")["ix"]
    y, d, _ = refs("valid")
    x = inputs("train")
    tag = torch.from_numpy(dense(metadata("train")))
    net = Joint()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.012)
    epochs, steps = 10, 110
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0015, epochs * steps, pct_start=0.12
    )
    best = -1
    history = []
    start = time.time()
    for e in range(epochs):
        net.train()
        total = 0.0
        for j in range(steps):
            ids = rng.integers(len(x), size=12)
            opt.zero_grad(set_to_none=True)
            v = loss(net(x[ids], 5), tag[ids])
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sched.step()
            total += v.item()
        net.eval()
        with torch.inference_mode():
            out = np.concatenate([net(batch)[0].numpy() for batch in vx.split(12)])[
                ix[:, 0], ix[:, 1]
            ]
        m = quality(out, y, d)
        if m["quality"] > best:
            save_file(net.state_dict(), str(M / "joint.safetensors"))
            np.save("joint_dev.npy", out)
            best = m["quality"]
        history.append({"epoch": e + 1, "loss": total / steps, **m})
        dump(R / "joint_history.json", history)
        print(
            "joint",
            e + 1,
            *(
                round(m[k] * 100, 2)
                for k in ("precision", "recall", "f1", "ap", "short")
            ),
            round(time.time() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
