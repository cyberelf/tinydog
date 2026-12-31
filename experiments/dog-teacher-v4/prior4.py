"""Portable Torch inference for the frozen V2/V3 members of the optional ensemble."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import ROOT, loadjson
from safetensors.torch import load_file
from torchaudio.compliance.kaldi import get_mel_banks

D = ROOT / "prior"
CFG = loadjson(D / "config.json")


def fc(x, w, p):
    return F.linear(x, w[p + ".weight"], w.get(p + ".bias"))


def ln(x, w, p):
    return F.layer_norm(x, (x.shape[-1],), w[p + ".weight"], w[p + ".bias"], 1e-5)


def conv(x, w, p, s=1, pad=1):
    return F.conv1d(
        x.transpose(1, 2),
        w[p + ".weight"].transpose(1, 2),
        w[p + ".bias"],
        stride=s,
        padding=pad,
    ).transpose(1, 2)


def agg(x):
    return 0.85 * x.amax(-1) + 0.15 * x.mean(-1)


@lru_cache
def kaldi():
    return get_mel_banks(128, 512, 16000, 20.0, 0.0, 100.0, -500.0, 1.0)[
        0
    ], torch.hann_window(400, periodic=False) ** 0.85


def fbank(x):
    mel, win = kaldi()
    u = (x * 32768).unfold(1, 400, 160)
    u = u - u.mean(-1, keepdim=True)
    u = u - 0.97 * torch.cat((u[:, :, :1], u[:, :, :-1]), dim=-1)
    power = torch.fft.rfft(u * win, n=512).abs().square()[:, :, :256]
    return (
        (power @ mel.T).clamp_min(torch.finfo(torch.float32).eps).log() - 15.41663
    ) / (2 * 6.55582)


class Prior:
    def __init__(self, device="cpu"):
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.enc = {
            k: a.to(device, dtype=self.dtype)
            for k, a in load_file(str(D / "beats-as2m.fp16.safetensors")).items()
        }
        self.weights = {
            p.stem: load_file(str(p))
            for p in D.glob("*.safetensors")
            if not p.name.startswith("beats-")
        }
        self.stats = {p.stem: dict(np.load(p)) for p in D.glob("*.npz")}
        self.bias = {}
        for n in (48, 96):
            delta = np.arange(n)[None] - np.arange(n)[:, None]
            a = np.abs(delta)
            ix = np.where(
                a < 80,
                a,
                80 + (np.log(np.maximum(a, 80) / 80) / np.log(10) * 80).astype(int),
            ) + 160 * (delta > 0)
            table = self.enc[
                "encoder.layers.0.self_attn.relative_attention_bias.weight"
            ]
            self.bias[n] = table[torch.tensor(ix, device=device)].permute(2, 0, 1)

    def beats(self, x, n):
        w = self.enc
        batch = x.shape[0]
        x = fbank(x)[:, : n * 2].to(device=self.device, dtype=self.dtype)
        x = (
            F.conv2d(x[:, None], w["patch_kernel"].permute(0, 3, 1, 2), stride=16)
            .flatten(2)
            .transpose(1, 2)
        )
        x = fc(ln(x, w, "layer_norm"), w, "post_extract_proj")
        kernel = w["pos_kernel"]
        if n == 48:
            kernel = kernel[:, 17:112]
        pos = F.conv1d(
            x.transpose(1, 2),
            kernel.transpose(1, 2),
            w["encoder.pos_conv.0.bias"],
            groups=16,
            padding=kernel.shape[1] // 2,
        )
        x = ln(x + F.gelu(pos.transpose(1, 2)[:, :n]), w, "encoder.layer_norm")
        outs = []
        for j in range(12):
            p = f"encoder.layers.{j}."
            att = p + "self_attn."
            q, k, v = (
                fc(x, w, att + t + "_proj").reshape(batch, n, 12, 64).transpose(1, 2)
                for t in "qkv"
            )
            gate = (
                fc(q, w, att + "grep_linear")
                .reshape(batch, 12, n, 2, 4)
                .sum(-1)
                .sigmoid()
            )
            bias = (
                2 + gate[..., :1] * (gate[..., 1:] * w[att + "grep_a"] - 1)
            ) * self.bias[n]
            z = (
                F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                .transpose(1, 2)
                .reshape(batch, n, 768)
            )
            x = ln(
                x * 24**0.25 + fc(z, w, att + "out_proj"), w, p + "self_attn_layer_norm"
            )
            h = fc(F.gelu(fc(x, w, p + "fc1")), w, p + "fc2")
            x = ln(x * 24**0.25 + h, w, p + "final_layer_norm")
            if j in (3, 6, 9, 11):
                outs.append(x.reshape(batch, n // 8, 8, 768).float().mean(2))
        return torch.stack(outs, dim=2).cpu().half().float()

    def standard(self, x, field):
        s = self.stats[field]
        return (
            (x.flatten(2) - torch.from_numpy(s["mean"])) / torch.from_numpy(s["scale"])
        ).clamp(-6, 6)

    def cnn(self, x):
        w = self.weights["conv720"]
        hz = 700 * np.expm1(np.linspace(np.log1p(50 / 700), np.log1p(7850 / 700), 82))
        f = np.arange(257)[:, None] * 16000 / 512
        mel = torch.tensor(
            np.minimum(
                (f - hz[:-2]) / np.diff(hz)[:-1], (hz[2:] - f) / np.diff(hz)[1:]
            ).clip(0),
            dtype=torch.float32,
        )
        frames = F.pad(x, (120, 120)).unfold(1, 400, 160) * torch.hann_window(
            400, periodic=False
        )
        z = (
            10
            * (torch.fft.rfft(frames, n=512).abs().square() @ mel)
            .clamp_min(1.0e-10)
            .log10()
        )
        z = (
            ((z - 0.5 * z.amax((1, 2), keepdim=True) + 15) / 21)
            .clamp(-2.2, 2.8)
            .unsqueeze(1)
        )

        def layer(x, key, stride=1):
            kw = w[key + "c.weight"].permute(0, 3, 1, 2)
            b = key + "b."
            y = F.conv2d(x, kw, stride=stride, padding=kw.shape[-1] // 2)
            return F.batch_norm(
                y,
                w[b + "running_mean"],
                w[b + "running_var"],
                w[b + "weight"],
                w[b + "bias"],
                eps=1.0e-4,
            )

        for j, s in enumerate([2, 2, 0, 2, 0, (1, 2), 0, (1, 2), 0]):
            p = f"layers.{j}."
            if s:
                z = F.silu(layer(z, p, s))
            else:
                z = F.silu(z + layer(F.silu(layer(z, p + "first.")), p + "last."))
        return agg(fc(z.mean(3).transpose(1, 2), w, "head")[:, :, 0])

    def block(self, x):
        # x holds consecutive 1 s windows from a single recording.
        left = F.pad(x[:-1], (0, 0, 1, 0))
        right = F.pad(x[1:], (0, 0, 0, 1))
        long = torch.cat([left[:, 320:8000], x, right[:, 8000:15680]], 1)
        quarter = torch.cat([x[:, 4000:], right[:, 8000:12000]], 1)
        hx = self.beats(x, 48)
        base = self.standard(hx, "beats")
        mid = self.standard(self.beats(quarter, 48), "beats")
        broad = self.standard(self.beats(long, 96), "long")
        scores = {"conv720": self.cnn(x)}
        for k in ("longA", "longB", "longC", "longD"):
            w = self.weights[k]
            y = F.silu(ln(fc(broad, w, "ip"), w, "ln"))
            z = (conv(y, w, "mix") + fc(y, w, "centre"))[:, 3:9]
            scores[k] = agg(fc(F.silu(ln(z, w, "n2")), w, "out").flatten(1))

        def neighbors(u, n):
            pad = F.pad(u, (0, 0, 0, 0, n, n))
            return torch.stack([pad[j : j + len(u)] for j in range(2 * n + 1)], 1)

        a, c, e = neighbors(base, 1).unbind(1)
        b = F.pad(mid[:-1], (0, 0, 0, 0, 1, 0))
        d = F.pad(mid[:-1], (0, 0, 0, 0, 0, 1))
        views = torch.stack((a, b, c, d, e), 1)
        for k in ("denseA", "denseB"):
            w = self.weights[k]
            a, b, c, d, e = F.silu(ln(fc(views, w, "proj"), w, "norm")).unbind(1)
            odd = fc(c, w, "c") + fc(torch.cat((a[:, 3:], e[:, :3]), 1), w, "other")
            even = fc(
                torch.cat((b[:, 1:3], 0.5 * (b[:, 3:] + d[:, :3]), d[:, 3:5]), 1),
                w,
                "mid",
            )
            f = torch.cat(
                (torch.stack((even[:, :6], odd), 2).flatten(1, 2), even[:, 6:]), 1
            )
            scores[k] = agg(
                fc(F.silu(ln(f + conv(f, w, "mix"), w, "post")), w, "out").flatten(1)
            )
        grid = neighbors(base.half().float(), 4)
        pool = grid.mean(2).half().float()
        for k in ("control", "home", "joint", "joint2", "noise", "wideA", "wideB"):
            w = self.weights[k]
            a, c, e = F.silu(ln(fc(grid[:, 3:6], w, "proj"), w, "norm")).unbind(1)
            z = torch.cat((a[:, 3:], e[:, :3]), 1)
            out = (
                fc(c, w, "center")
                + conv(c, w, "local")
                + fc(z, w, "align")
                + fc(c * z, w, "bilinear")
            )
            if k.startswith("wide"):
                h = F.silu(ln(fc(pool, w, "proj"), w, "norm"))
                region = F.silu(conv(h, w, "seq", 2, 0))
                out = (
                    out
                    + (
                        fc(region.mean(1) + 0.4 * region.amax(1), w, "local_gate")
                        + fc(h[:, 4] - h.mean(1), w, "contrast")
                    )[:, None]
                )
            scores[k] = agg(
                fc(F.silu(ln(out, w, "post")), w, "out").reshape(len(x), -1, 3)[:, :, 0]
            )
        w = self.weights["tag9"]
        t = self.stats["tags_norm"]
        z = self.stats["audioset"]
        values = F.linear(hx[:, :, -1], torch.tensor(z["W"]), torch.tensor(z["bias"]))
        tags = neighbors(
            ((values - torch.tensor(t["mean"])) / torch.tensor(t["scale"])).clamp(
                -5, 5
            ),
            4,
        )
        h = F.silu(fc(tags, w, "prepare"))
        c = h[:, 4]
        other = torch.cat((h[:, 3, 3:], h[:, 5, :3]), 1)
        z = (
            fc(c, w, "shared")
            + conv(c, w, "mix")
            + fc(other, w, "other")
            + fc(h.mean((1, 2)), w, "context")[:, None]
        )
        scores["tag9"] = agg(fc(F.silu(ln(z, w, "norm")), w, "out").flatten(1))
        for k, v in CFG.items():
            scores[k] = sum(scores[j] * f for j, f in v["weights"].items())
        return {k: scores[k].numpy() for k in CFG}

    @torch.inference_mode()
    def score(self, wave):
        if len(wave) < 16000:
            wave = np.pad(wave, (0, 16000 - len(wave)))
        x = torch.tensor(wave).unfold(0, 16000, 8000)
        out = {k: [] for k in CFG}
        for i in range(0, len(x), 48):
            lo = max(0, i - 4)
            j = min(len(x), i + 48)
            for k, z in self.block(x[lo : j + 4]).items():
                out[k].append(z[i - lo : j - lo])
        return {k: np.concatenate(v) for k, v in out.items()}
