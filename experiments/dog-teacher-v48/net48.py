"""Three ATST blocks, original CNN/ATST fusion, frame and boundary evidence."""

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from audio4 import ROOT as BASE
from mlx import nn
from net38 import dense, dropout, grid, norm
from safetensors import safe_open
from tap48 import DEPTH, TICKS, C, D, N

MODES = ["fixed", "tune", "edges", "rank"]
S = 112


def load():
    prefix = "as_model.model.atst."
    with safe_open(
        Path(BASE) / "weights" / "atst.safetensors", framework="numpy"
    ) as ck:
        weights = {
            k[len(prefix) + 7 :]: mx.array(ck.get_tensor(k), dtype=mx.float32)
            for k in list(ck.keys())
            if any(k.startswith(prefix + f"blocks.{j}.") for j in range(DEPTH, 12))
        }

        def get(k):
            return ck.get_tensor(k).astype("f")

        # The two original linear projections have no activation between them.
        cat = get("cat_tf.weight")
        linear = cat[:, C:] @ get("as_model.head_linear_layer.weight")
        offset = get("cat_tf.bias") + cat[:, C:] @ get(
            "as_model.head_linear_layer.bias"
        )
        fused = {
            "frame.weight": mx.array(get(prefix + "norm_frame.weight")),
            "frame.bias": mx.array(get(prefix + "norm_frame.bias")),
            "fusion.weight": mx.array(np.column_stack([cat[:, :C], linear])),
            "fusion.bias": mx.array(offset),
        }
    a = np.zeros((TICKS, N), "f")
    for i in range(TICKS):
        l = i * N // TICKS
        r = ((i + 1) * N + TICKS - 1) // TICKS
        a[i, l:r] = 1 / (r - l)
    fused["pool"] = mx.array(a)
    return weights, fused


def blocks(x, w, adapter):
    b, t, _ = x.shape

    def ln(z, k):
        return mx.fast.layer_norm(
            z, w[k + ".weight"].astype(z.dtype), w[k + ".bias"].astype(z.dtype), 1e-6
        )

    for i in range(DEPTH, 12):
        p = f"{i}."
        z = ln(x, p + "norm1")
        qkv = z @ w[p + "attn.qkv.weight"].astype(z.dtype).T
        if adapter:
            delta = (z.astype(mx.float32) @ adapter[p + "a"]) @ adapter[p + "b"]
            qkv = qkv + delta.astype(z.dtype)
        qkv = qkv.reshape(b, t, 3, 12, 64)
        q, k, v = [qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
        f = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
        x = x + dense(f.transpose(0, 2, 1, 3).reshape(b, t, D), w, p + "attn.proj")
        z = dense(ln(x, p + "norm2"), w, p + "mlp.fc1")
        x = x + dense(nn.gelu(z), w, p + "mlp.fc2")
    return x


def project(x, c, f):
    u = mx.fast.layer_norm(x, f["frame.weight"], f["frame.bias"], 1e-6)
    z = f["pool"] @ u
    y = dense(mx.concatenate([c, z], axis=2), f, "fusion")
    return z, y


def init(seed, mode):
    if mode not in MODES:
        raise ValueError(mode)
    w, f = load()
    rng = np.random.default_rng(seed)
    head = {}

    def param(k, shape, gain=1.0):
        head[k + ".weight"] = mx.array(
            (
                rng.standard_normal(shape) * (gain / math.sqrt(math.prod(shape[1:])))
            ).astype("f")
        )
        head[k + ".bias"] = mx.zeros((shape[0],))

    def ln(k, n):
        head[k + ".weight"] = mx.ones((n,))
        head[k + ".bias"] = mx.zeros((n,))

    for k, n, g in [("acoustic", D, 0.8), ("prior", 256, 0.7), ("cnn", C, 0.5)]:
        ln(k + "_norm", n)
        param(k, (S, n), g)
    for i in range(4):
        ln("n" + str(i), S)
        param("f" + str(i), (S, 5, S), 0.68)
    ln("final", S)
    param("frame", (1, S), 0.30)
    param("win", (96, 4 * S), 0.75)
    param("pred", (1, 96), 0.25)
    head["mix"] = mx.array([0.60])
    adapter = {}
    if mode == "rank":
        for j in range(DEPTH, 12):
            adapter[f"{j}.a"] = mx.array(
                (rng.standard_normal((D, 24)) / math.sqrt(D)).astype("f")
            )
            adapter[f"{j}.b"] = mx.zeros((24, D * 3))
    tuning = mode in ("tune", "edges")
    train = {"backbone": w if tuning else {}, "adapter": adapter, "head": head}
    fixed = {"base": {} if tuning else w, "merge": f, "interp": grid(TICKS, 160)}
    mx.eval(train, fixed)
    return train, fixed


def forward(train, fixed, obs, training=False):
    w = train["backbone"] or fixed["base"]
    h = train["head"]
    b = len(obs)
    x = obs[:, : N * D].reshape(b, N, D)
    c = obs[:, N * D :].reshape(b, TICKS, C).astype(mx.float32)
    x = blocks(x, w, train["adapter"]).astype(mx.float32)
    a, p = project(x, c, fixed["merge"])

    def branch(u, k):
        return dense(dropout(norm(u, h, k + "_norm"), 0.2, training, True), h, k)

    y = branch(a, "acoustic") + branch(p, "prior") + branch(c, "cnn")
    for i, d in enumerate([1, 2, 4, 1]):
        t = dropout(nn.gelu(norm(y, h, "n" + str(i))), 0.15, training, True)
        y = (
            y
            + mx.conv1d(t, h[f"f{i}.weight"], padding=2 * d, dilation=d)
            + h[f"f{i}.bias"]
        )
    y = norm(y, h, "final")
    f = dense(y, h, "frame")
    z = (fixed["interp"] @ mx.concatenate([f, y], axis=-1)).reshape(b, 40, 4, S + 1)
    parts = mx.concatenate([z[:, k : k + 37] for k in range(4)], axis=2)
    peak = mx.max(parts, axis=2)
    mid = mx.mean(parts[:, :, 4:12, 1:], axis=2)
    on = mx.mean(parts[:, :, :4, 1:], axis=2)
    off = mx.mean(parts[:, :, -4:, 1:], axis=2)
    v = mx.concatenate([peak[:, :, 1:], mid, on, off], axis=-1)
    pred = dense(dropout(nn.gelu(dense(v, h, "win")), 0.17, training), h, "pred")
    return f[:, :, 0], pred[:, :, 0] + h["mix"] * peak[:, :, 0]


def loss(train, fixed, x, y, weight, edges=False):
    frame, win = forward(train, fixed, x, True)

    def term(a, b, c):
        return ((mx.logaddexp(a, 0.0) - a * b) * c).sum() / mx.maximum(c.sum(), 1.0)

    label = y[:, TICKS:]
    use = weight[:, TICKS:]
    z = term(win, label, use) + 0.68 * term(frame, y[:, :TICKS], weight[:, :TICKS])
    if edges:
        for k in [1, 2]:
            change = label[:, k:] - label[:, :-k]
            w = mx.minimum(use[:, k:], use[:, :-k]) * mx.abs(change)
            diff = (win[:, k:] - win[:, :-k]) * change
            z = z + 0.13 * term(diff - 0.35, mx.ones_like(diff), w)
    return z
