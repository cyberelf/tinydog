"""Adapt four BEATs blocks on Apple Silicon. Keep the native frequency grid.
Use a separate, higher-rate convolutional front end for timing.
"""

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as opt
import numpy as np
from audio4 import ROOT as BASE
from mlx import nn
from safetensors import safe_open

N = 496
D = 768
C = 128
TICKS = 156
MODES = ["fixed", "tune", "rank", "mask"]
S = 128


def bias_matrix(w):
    ix = np.arange(N)
    steps = ix[None, :] - ix[:, None]
    mag = np.abs(steps)
    bins = np.where(
        mag < 80, mag, 80 + (np.log10(np.maximum(mag, 80) / 80) * 80).astype(int)
    ).clip(max=159)
    return w[bins + 160 * (steps > 0)].transpose(2, 0, 1).copy()


def grid(n, m):
    sample = ((np.arange(m) + 0.5) * n / m - 0.5).clip(0, n - 1)
    a = np.floor(sample).astype(int)
    b = (a + 1).clip(max=n - 1)
    eye = np.eye(n, dtype="f")
    return mx.array(
        (eye[a] * (1 - (sample - a)[:, None]) + eye[b] * (sample - a)[:, None]).astype(
            "f"
        )
    )


def load():
    prefix = "as_model.model.encoder.layers."
    with safe_open(
        Path(BASE) / "weights" / "beats.safetensors", framework="numpy"
    ) as ck:
        bias = bias_matrix(
            ck.get_tensor(prefix + "0.self_attn.relative_attention_bias.weight").astype(
                "f"
            )
        )
        weights = {}
        for i in range(8, 12):
            pre = prefix + str(i) + "."
            names = ck.keys()
            for k in names:
                if k.startswith(pre) and "relative_attention_bias" not in k:
                    weights[k[len(prefix) :]] = mx.array(
                        ck.get_tensor(k), dtype=mx.float32
                    )
    return weights, mx.array(bias)


def dense(x, w, p):
    t = w[p + ".weight"].astype(x.dtype)
    return x @ t.T + w[p + ".bias"].astype(x.dtype)


def norm(x, w, p):
    return mx.fast.layer_norm(
        x, w[p + ".weight"].astype(x.dtype), w[p + ".bias"].astype(x.dtype), 1e-5
    )


def blocks(x, params, bias, adapter):
    b, t, c = x.shape
    alpha = 24**0.25
    for i in range(8, 12):
        p = str(i) + "."
        att = p + "self_attn."

        def project(k, att=att, x=x):
            key = att + k + "_proj"
            z = dense(x, params, key)
            if key + ".A" in adapter:
                z = z + (x @ adapter[key + ".A"].astype(x.dtype)) @ adapter[
                    key + ".B"
                ].astype(x.dtype)
            return z.reshape(b, t, 12, 64).transpose(0, 2, 1, 3)

        q, k, v = [project(k) for k in "qkv"]
        g = mx.sigmoid(
            dense(q, params, att + "grep_linear").reshape(b, 12, t, 2, 4).sum(axis=-1)
        )
        a, d = mx.split(g, 2, axis=-1)
        mask = (a * (d * params[att + "grep_a"].astype(x.dtype) - 1) + 2) * bias.astype(
            x.dtype
        )
        z = (
            mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            .transpose(0, 2, 1, 3)
            .reshape(b, t, c)
        )
        x = norm(
            alpha * x + dense(z, params, att + "out_proj"),
            params,
            p + "self_attn_layer_norm",
        )
        y = dense(nn.gelu(dense(x, params, p + "fc1")), params, p + "fc2")
        x = norm(alpha * x + y, params, p + "final_layer_norm")
    return x


def init(seed, mode):
    rng = np.random.default_rng(seed)
    w, b = load()
    head = {}

    def param(k, shape, gain=1.0):
        fan = math.prod(shape[1:])
        head[k + ".weight"] = mx.array(
            (rng.standard_normal(shape) * (gain / math.sqrt(fan))).astype("f")
        )
        head[k + ".bias"] = mx.zeros((shape[0],))

    def ln(k, n):
        head[k + ".weight"] = mx.ones((n,))
        head[k + ".bias"] = mx.zeros((n,))

    ln("s", D)
    ln("cnn", C)
    param("band", (1, D), 0.05)
    param("semantic", (S, D))
    param("local", (S, C), 0.6)
    for i in range(3):
        ln("n" + str(i), S)
        param("f" + str(i), (S, 5, S), 0.70)
    ln("final", S)
    param("frame", (1, S), 0.3)
    param("win", (96, 3 * S), 0.8)
    param("pred", (1, 96), 0.25)
    head["mix"] = mx.array([0.66])
    adap = {}
    if mode == "rank":
        for i in range(8, 12):
            for k in "qv":
                pre = f"{i}.self_attn.{k}_proj"
                adap[pre + ".A"] = mx.array(
                    (rng.standard_normal((D, 16)) / math.sqrt(D)).astype("f")
                )
                adap[pre + ".B"] = mx.zeros((16, D))
    train_encoder = mode in ("mask", "tune")
    train = {"backbone": w if train_encoder else {}, "adapter": adap, "head": head}
    fixed = {
        "base": {} if train_encoder else w,
        "attention": b,
        "time": grid(62, TICKS),
        "interp": grid(TICKS, 160),
    }
    mx.eval(train, fixed)
    return train, fixed


def dropout(x, p, training, share=False):
    if not training:
        return x
    shape = (len(x), 1, x.shape[-1]) if share else x.shape
    return x * mx.random.bernoulli(1.0 - p, shape=shape).astype(x.dtype) / (1 - p)


def forward(train, fixed, obs, training=False, masking=False):
    w = train["backbone"] or fixed["base"]
    h = train["head"]
    b = obs.shape[0]
    x = obs[:, : N * D].reshape(b, N, D)
    c = obs[:, N * D :].reshape(b, TICKS, C).astype(mx.float32)
    if training and masking:
        base = mx.random.randint(0, 62, shape=(b, 1))
        offset = mx.arange(N)[None, :] // 8 - base
        hide = (offset >= 0) & (offset < 2) & mx.random.bernoulli(0.38, shape=(b, 1))
        band = mx.arange(N)[None, :] % 8
        kill = (band == mx.random.randint(0, 8, shape=(b, 1))) & mx.random.bernoulli(
            0.52, shape=(b, 1)
        )
        x = mx.where((hide | kill)[:, :, None], mx.mean(x, axis=1, keepdims=True), x)
    x = blocks(x, w, fixed["attention"], train["adapter"]).astype(mx.float32)
    x = norm(x.reshape(b, 62, 8, D), h, "s")
    q = mx.softmax(dense(x, h, "band"), axis=2)
    sem = dense(dropout((q * x).sum(axis=2), 0.18, training, True), h, "semantic")
    y = fixed["time"] @ sem + dense(
        dropout(norm(c, h, "cnn"), 0.16, training, True), h, "local"
    )
    for i, d in enumerate((1, 2, 4)):
        pre = "f" + str(i)
        t = dropout(nn.gelu(norm(y, h, "n" + str(i))), 0.15, training, True)
        y = (
            y
            + mx.conv1d(t, h[pre + ".weight"], padding=d * 2, dilation=d)
            + h[pre + ".bias"]
        )
    y = norm(y, h, "final")
    f = dense(y, h, "frame")
    z = (fixed["interp"] @ mx.concatenate([f, y], axis=-1)).reshape(b, 40, 4, S + 1)
    parts = mx.concatenate([z[:, k : k + 37] for k in range(4)], axis=2)
    peak = mx.max(parts, axis=2)
    mid = mx.mean(parts[:, :, 4:12, 1:], axis=2)
    s = mx.concatenate([peak[:, :, 1:], mid, parts[:, :, :, 1:].mean(axis=2)], axis=-1)
    p = dense(dropout(nn.gelu(dense(s, h, "win")), 0.16, training), h, "pred")
    return f[:, :, 0], p[:, :, 0] + h["mix"] * peak[:, :, 0]


def loss(train, fixed, x, y, weight, masking):
    frame, win = forward(train, fixed, x, True, masking)

    def term(a, b, c):
        return ((mx.logaddexp(a, 0.0) - a * b) * c).sum() / mx.maximum(c.sum(), 1.0)

    return term(win, y[:, TICKS:], weight[:, TICKS:]) + 0.72 * term(
        frame, y[:, :TICKS], weight[:, :TICKS]
    )


def bench(n, mode):
    train, fixed = init(3803, mode)
    batch = mx.random.normal((n, N * D + TICKS * C)).astype(mx.float16)
    y = mx.random.bernoulli(0.3, shape=(n, TICKS + 37)).astype(mx.float32)
    weight = mx.ones_like(y)
    fn = mx.value_and_grad(lambda t, x, a, b: loss(t, fixed, x, a, b, mode == "mask"))
    op = opt.AdamW(1e-5)
    for i in range(4):
        now = time.monotonic()
        val, grad = fn(train, batch, y, weight)
        train = op.apply_gradients(grad, train)
        mx.eval(train, op.state, val)
        print(
            mode,
            i,
            round(float(val.item()), 5),
            round(time.monotonic() - now, 3),
            round(mx.get_peak_memory() / 1e9, 2),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("modes", nargs="+", choices=MODES)
    a = ap.parse_args()
    mx.set_cache_limit(400 * 1024**2)
    for k in a.modes:
        bench(a.n, k)
