"""Standalone MLX inference for fixed lists of queries, checked against M3L."""

import math

import mlx.core as mx
import numpy as np
import torch
from canine import beats_pack
from mlx import nn
from model64 import TASKS, frontend
from net38 import blocks, dense, norm
from specialist import beats_mel


def kernels(w):
    # Convert the learned convolution and batch-normalization parameters once.
    # The last temporal convolution is transposed with unit stride.
    d = dict(w)
    for i in range(1, 7):
        for j in [0, 3]:
            c = "audio_encoder.cnn." + str(i) + "."
            k = c + str(j) + "."
            t = c + str(j + 1) + "."
            scale = d[t + "weight"] / (d[t + "running_var"] + 1e-5).sqrt()
            d[k + "bias"] = d[t + "bias"] - d[t + "running_mean"] * scale
            d[k + "weight"] = (
                (d[k + "weight"] * scale[:, None, None, None])
                .permute(0, 2, 3, 1)
                .contiguous()
            )
    d["audio_encoder.lin_emb.0.weight"] = d["audio_encoder.lin_emb.0.weight"].squeeze(
        -1
    )
    for i in range(4):
        p = f"attn_blocks.{i}.ffn_a."
        k = p + "3.weight"
        d[k] = d[k].permute(0, 2, 1)
        k = p + "6.weight"
        d[k] = d[k].flip(-1).permute(1, 2, 0)
    return d


class Network:
    def __init__(self, weights, pre, enc, queries, half):
        self.pre = pre
        dtype = mx.float16 if half else mx.float32
        self.dtype = dtype

        def convert(x):
            return mx.array(x.detach().float().contiguous().numpy()).astype(dtype)

        def mapping(raw):
            data = {}
            for k, v in raw.items():
                if not v.is_floating_point():
                    continue
                data[k] = convert(v)
                if v.numel() > 5000000:
                    mx.eval(data[k])
            mx.eval(data)
            return data

        self.w = mapping(kernels(weights))
        enc, bias = beats_pack(enc["model"], "cpu", torch.float32)
        enc["patch_embedding.weight"] = enc["patch_embedding.weight"].permute(
            0, 2, 3, 1
        )
        enc["pos"] = enc["pos"].permute(0, 2, 1)
        self.beats = mapping(enc)
        self.bias = convert(bias)
        self.chunks = []
        for offset in [0, 4, 8]:
            chunk = {}
            for k, v in self.beats.items():
                if k.startswith("encoder.layers."):
                    s = k.split(".")
                    j = int(s[2]) - offset
                    if 0 <= j < 4:
                        chunk[str(j + 8) + "." + ".".join(s[3:])] = v
            self.chunks.append(chunk)
        pos = torch.arange(1, 157) * 2 * math.pi / 156
        a = pos[:, None] * weights["attn_blocks.0.pe.div_term"][None, :]
        self.pos = convert(torch.stack([a.sin(), a.cos()], -1).flatten(1))
        self.pool = convert(
            torch.nn.functional.adaptive_avg_pool1d(torch.eye(496), 156).T
        )
        self.q = [
            norm(dense(convert(v), self.w, "text_encoder.lin"), self.w, "norm1_l")
            for v in queries.split([len(k) for k in TASKS])
        ]
        mx.eval(self.pool, self.q, self.pos, self.bias)

    def extract(self, wave):
        w = self.beats
        a = mx.array(beats_mel(wave)[:, 0].numpy()).astype(self.dtype)
        h = mx.conv2d(a[..., None], w["patch_embedding.weight"], stride=16)
        h = dense(
            norm(h.reshape(len(a), -1, h.shape[-1]), w, "layer_norm"),
            w,
            "post_extract_proj",
        )
        pos = (
            mx.conv1d(h, w["pos"], padding=64, groups=16)[:, :-1]
            + w["encoder.pos_conv.0.bias"]
        )
        h = norm(h + nn.gelu(pos), w, "encoder.layer_norm")
        for subset in self.chunks:
            h = blocks(h, subset, self.bias, {})
        return h

    def audio(self, wave, emb):
        w = self.w
        x = mx.array(
            frontend(wave, self.pre).transpose(1, 2).contiguous().numpy()
        ).astype(self.dtype)[..., None]
        for i in range(1, 7):
            for j in (0, 3):
                k = f"audio_encoder.cnn.{i}.{j}."
                x = nn.relu(mx.conv2d(x, w[k + "weight"], padding=1) + w[k + "bias"])
            if i <= 3:
                x = nn.AvgPool2d(2, 2)(x)
        y = x.mean(1)
        if y.shape[1] != 156:
            raise ValueError(y.shape)
        return dense(
            mx.concatenate([y, self.pool @ emb], axis=-1), w, "audio_encoder.lin_emb.0"
        )

    def attention(self, q, k, v, name):
        w = self.w
        ws = mx.split(w[name + ".in_proj_weight"], 3, axis=0)
        bs = mx.split(w[name + ".in_proj_bias"], 3, axis=0)

        def project(x, a, b):
            return (x @ a.T + b).reshape(len(x), -1, 12, 64).transpose(0, 2, 1, 3)

        z = [project(x, a, b) for x, a, b in zip((q, k, v), ws, bs, strict=True)]
        h = mx.fast.scaled_dot_product_attention(*z, scale=0.125)
        return dense(h.transpose(0, 2, 1, 3).reshape(q.shape), w, name + ".out_proj")

    def self_attention(self, x, name, pos=0.0):
        q = x + pos
        y = norm(
            x + self.attention(q, q, x, name + ".self_attn"), self.w, name + ".norm1"
        )
        h = dense(
            nn.relu(dense(y, self.w, name + ".linear1")), self.w, name + ".linear2"
        )
        return norm(y + h, self.w, name + ".norm2")

    def task(self, h, query):
        w = self.w
        y = mx.broadcast_to(query, (len(h), *query.shape))
        x = norm(h, w, "norm1_a")
        for i in range(4):
            p = f"attn_blocks.{i}."
            z = x + self.pos
            a = self.attention(z, y, y, p + "cross_attn_a")
            b = self.attention(y, z, x, p + "cross_attn_l")
            x = self.self_attention(x + a, p + "self_attn_a", self.pos)
            y = self.self_attention(y + b, p + "self_attn_l")
            u = norm(x, w, p + "ffn_a.0")
            for j in (3, 6):
                k = p + f"ffn_a.{j}."
                u = mx.conv1d(u, w[k + "weight"], padding=5) + w[k + "bias"]
                if j == 3:
                    u = nn.silu(u)
            x = norm(x + u, w, p + "norm1_a")
        weak = dense(nn.silu(dense(y, w, "clip_head.0")), w, "clip_head.3")
        return x.astype(mx.float32) @ y.astype(mx.float32).transpose(
            0, 2, 1
        ), weak.squeeze(-1)

    @torch.inference_mode()
    def predict(self, wave, extra=False):
        emb = self.extract(wave)
        audio = self.audio(wave, emb)
        mx.eval(emb, audio)

        def one(q):
            y, z = self.task(audio, q)
            mx.eval(y, z)
            return y, z

        v = tuple(
            mx.concatenate(a, -1) for a in zip(*(one(q) for q in self.q), strict=True)
        )
        return [np.asarray(z).astype("f") for z in ((emb, audio, *v) if extra else v)]
