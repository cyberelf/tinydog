"""Final transformer block, dense 20 ms supervision and a 1 s detector."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from audio4 import E, M
from safetensors.torch import load_file
from torch import nn


@lru_cache(maxsize=2)
def pretrained(encoder):
    stem = "blocks.11."
    end = "norm_frame" if encoder == "atst" else "norm"
    src = load_file(str(E / (encoder + ".safetensors")))
    items = {}
    for key, v in src.items():
        if key.startswith(stem):
            key = key[len(stem) :]
        elif key.startswith(end + "."):
            key = "out" + key[len(end) :]
        elif not key.startswith("strong_head."):
            continue
        items[key.replace(".", "_")] = v.float()
    return items


class LastBlock(nn.Module):
    def __init__(self, key, trainable):
        super().__init__()
        self.key = key
        for name, w in pretrained(key).items():
            if name.startswith("strong_head_"):
                self.register_buffer(name, w.clone())
            else:
                self.register_parameter(
                    name, nn.Parameter(w.clone(), requires_grad=trainable)
                )

    def forward(self, x):
        def param(name):
            t = getattr(self, name, None)
            return t.to(x.dtype) if t is not None else None

        def fc(a, k):
            return F.linear(a, param(k + "_weight"), param(k + "_bias"))

        def ln(a, k):
            return F.layer_norm(
                a, (768,), param(k + "_weight"), param(k + "_bias"), 1e-6
            )

        b, t, _ = x.shape
        att = fc(ln(x, "norm1"), "attn_qkv").reshape(b, t, 3, 12, 64)
        q, k, v = att.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, 768)
        x = x + fc(h, "attn_proj")
        x = x + fc(F.gelu(fc(ln(x, "norm2"), "mlp_fc1")), "mlp_fc2")
        x = ln(x[:, -250:], "out")
        return x, fc(x, "strong_head")


class Timing(nn.Module):
    def __init__(self):
        super().__init__()
        d = 64
        self.top = nn.Linear(768, d)
        self.mid = nn.Linear(768, d)
        self.tags = nn.Linear(20, d)
        self.norm = nn.LayerNorm(d)
        self.local = nn.Sequential(
            nn.Linear(d * 3, 2 * d), nn.LayerNorm(2 * d), nn.SiLU()
        )
        self.frame = nn.Linear(d, 1)
        self.region = nn.Sequential(
            nn.Linear(d * 4, d), nn.SiLU(), nn.Dropout(0.20), nn.Linear(d, 1)
        )
        self.drop = nn.Dropout(0.2)

    def forward(self, mid, top, tags):
        def normalized(a):
            x = F.layer_norm(a.float(), (768,))
            return x * F.dropout(torch.ones_like(x[:, :1]), 0.25, self.training)

        h = (
            self.top(normalized(top))
            + self.mid(normalized(mid))
            + self.tags((tags.float() / 5).clamp(-6, 6))
        )
        h = F.silu(self.norm(h))
        p = F.pad(h, (0, 0, 1, 1))
        h = self.local(torch.cat([p[:, :-2], p[:, 1:-1], p[:, 2:]], 2))
        h = h.reshape(len(h), 20, 25, 64)
        # 20 successive half seconds per chunk, 25 positions per half second.
        logits = self.frame(self.drop(h)).squeeze(-1)
        peak = logits.amax(-1)
        avg = logits.mean(-1)
        high = h.amax(2)
        mean = h.mean(2)
        peak = torch.maximum(peak[:, :-1], peak[:, 1:])
        avg = (avg[:, :-1] + avg[:, 1:]) * 0.5
        middle = (mean[:, :-1] + mean[:, 1:]) * 0.5
        outside = F.pad(mean, (0, 0, 1, 1))
        outside = (outside[:, :-3] + outside[:, 3:]) * 0.5
        maximum = torch.maximum(high[:, :-1], high[:, 1:])
        rim = (h[:, :-1, :3].mean(2) + h[:, 1:, -3:].mean(2)) * 0.5
        u = torch.cat([middle, maximum, middle - outside, rim - outside], -1)
        local = self.region(self.drop(u)).squeeze(-1)
        score = 0.65 * peak + 0.10 * avg + 0.25 * local
        return score, logits.flatten(1), local


class Model(nn.Module):
    def __init__(self, enc, tune):
        super().__init__()
        self.enc = enc
        self.last = LastBlock(enc, tune)
        self.head = Timing()

    def forward(self, x):
        top, tags = self.last(x[:, 250:])
        return self.head(x[:, :250], top, tags)

    def export(self):
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.named_parameters()
            if v.requires_grad
        }


def restore(name, device="cpu"):
    d = load_file(str(M / (name + ".safetensors")))
    m = Model(name.split("_")[0], any(k.startswith("last.") for k in d))
    assert d.keys() == {k for k, v in m.named_parameters() if v.requires_grad}
    m.load_state_dict(d, strict=False)
    return m.to(device).eval()


def dtype(device):
    return torch.float32 if device == "cpu" else torch.float16
