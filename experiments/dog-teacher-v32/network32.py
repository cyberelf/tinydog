"""Retain the original two-direction recurrent weights and optimize timing directly."""

import argparse
import time

import torch
from audio4 import ROOT
from safetensors.torch import load_file
from specialist import subset
from taps32 import COUNT, D
from torch import nn
from torch.nn import functional as F

MODES = ["fixed", "near", "pool", "both", "cold", "focus"]
DOG = 4


class Detector(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.rnn = nn.GRU(D, D, 2, batch_first=True, bidirectional=True)
        self.frame = nn.Linear(2 * D, 1)
        self.mix = nn.Parameter(torch.zeros(D))
        self.skip = nn.Linear(D, D, bias=False)
        self.project = nn.Sequential(
            nn.LayerNorm(2 * D), nn.Linear(2 * D, 64), nn.GELU()
        )
        self.local = nn.Sequential(
            nn.Linear(2 * 64, 48), nn.GELU(), nn.Dropout(0.18), nn.Linear(48, 1)
        )
        self.drop = nn.Dropout1d(0.14)
        self.w = nn.Parameter(torch.tensor(0.8))
        nn.init.zeros_(self.skip.weight)
        if mode != "cold":
            file = ROOT / "weights" / "beats.safetensors"
            ck = load_file(str(file))
            self.rnn.load_state_dict(subset(ck, "rnn.rnn."))
            with torch.no_grad():
                self.frame.weight.copy_(ck["dense.weight"][DOG : DOG + 1])
                self.frame.bias.copy_(ck["dense.bias"][DOG : DOG + 1])
        if mode == "fixed":
            self.rnn.requires_grad_(False)

    def forward(self, x):
        native, avg = x.unbind(-1)
        if self.mode in ["both", "focus"]:
            h = (
                native
                + (avg - native) * torch.sigmoid(self.mix)
                + self.skip(avg - native)
            )
            if self.training:
                # Erase an entire short interval from selected training blocks.
                start = torch.randint(0, COUNT, (len(x), 1), device=x.device)
                gap = torch.arange(COUNT, device=x.device)[None, :] - start
                off = (
                    (torch.rand(len(x), 1, device=x.device) < 0.30)
                    & (gap >= 0)
                    & (gap < 4)
                )
                h = h.masked_fill(off[:, :, None], 0.0)
        else:
            h = avg if self.mode == "pool" else native
        h = self.drop(h.transpose(1, 2)).transpose(1, 2).contiguous()
        h, _ = self.rnn(h)
        q = self.frame(h).squeeze(-1)
        out = torch.cat([q[:, :, None], self.project(h)], -1)
        # 16 interpolated samples per second followed by one-second pooling.
        t = F.interpolate(
            out.transpose(1, 2), size=160, mode="linear", align_corners=False
        )
        peak = F.max_pool1d(t, 16, 4)
        mean = F.avg_pool1d(t[:, 1:], 16, 4)
        z = self.local(torch.cat([peak[:, 1:], mean], 1).transpose(1, 2)).squeeze(-1)
        return q, self.w * peak[:, 0] + z


def cost(output, labels, weights, focus=False):
    a, v = output

    def term(q, y, w):
        loss = F.softplus(q) - y * q
        if focus:
            loss = loss * (1.0 - 0.7 * torch.exp(-loss))
        return (loss * w).sum() / w.sum().clamp_min(1.0)

    return term(v, labels[:, COUNT:], weights[:, COUNT:]) + 0.72 * term(
        a, labels[:, :COUNT], weights[:, :COUNT]
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", default=24, type=int)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(3203)
    model = Detector("both").to(args.device)
    print(sum(t.numel() for t in model.parameters()), flush=True)
    x = torch.randn(args.n, COUNT, D, 2, device=args.device)
    target = torch.randint(0, 2, (args.n, COUNT + 37), device=args.device).float()
    for j in range(4):
        t = time.time()
        model.zero_grad(set_to_none=True)
        pair = model(x)
        loss = cost(pair, target, torch.ones_like(target))
        loss.backward()
        print(j, round(loss.item(), 4), round(time.time() - t, 4), flush=True)
