"""Cache BEATs after block eight and the parallel local CNN before fusion."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from specialist import Specialist, beats, beats_mel, cnn_input, dense
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
DEPTH = 8
N = 496
TICKS = 156
D = 768
C = 128
SIZE = N * D + TICKS * C


def states(mel, w, bias):
    def ln(a, p):
        return F.layer_norm(a, (a.size(-1),), w[p + ".weight"], w[p + ".bias"])

    x = F.conv2d(mel, w["patch_embedding.weight"], stride=16).flatten(2).transpose(1, 2)
    x = dense(ln(x, "layer_norm"), w, "post_extract_proj")
    pos = F.conv1d(
        x.transpose(1, 2), w["pos"], w["encoder.pos_conv.0.bias"], padding=64, groups=16
    )
    x = ln(x + F.gelu(pos[:, :, :-1].transpose(1, 2)), "encoder.layer_norm")
    b, t, c = x.shape
    alpha = 24**0.25
    for i in range(12):
        p = f"encoder.layers.{i}."
        att = p + "self_attn."
        q, k, v = [
            dense(x, w, att + key + "_proj").view(b, t, 12, 64).transpose(1, 2)
            for key in "qkv"
        ]
        g = dense(q, w, att + "grep_linear").reshape(b, 12, t, 2, 4).sum(-1).sigmoid()
        a, d = g.chunk(2, -1)
        mask = (a * (d * w[att + "grep_a"] - 1) + 2) * bias
        z = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            .transpose(1, 2)
            .reshape(b, t, c)
        )
        x = ln(alpha * x + dense(z, w, att + "out_proj"), p + "self_attn_layer_norm")
        y = dense(F.gelu(dense(x, w, p + "fc1")), w, p + "fc2")
        x = ln(alpha * x + y, p + "final_layer_norm")
        yield x


@torch.inference_mode()
def encode(model, x):
    c = model.conv(cnn_input(x).to(model.device, model.dt))
    mel = beats_mel(x).to(model.device, model.dt)
    for i, v in enumerate(states(mel, model.enc, model.bias), 1):
        if i == DEPTH:
            if v.shape[1:] != (N, D) or c.shape[1:] != (TICKS, C):
                raise ValueError((v.shape, c.shape))
            return torch.cat([v.flatten(1), c.flatten(1)], 1).cpu().numpy()
    raise ValueError("depth")


@torch.inference_mode()
def check(model):
    torch.manual_seed(3803)
    wave = torch.randn(2, 160000) * 0.06
    wave[:, 91000:] = 0.0
    mel = beats_mel(wave).to(model.device, model.dt)
    v = beats(mel, model.enc, model.bias)
    layers = list(states(mel, model.enc, model.bias))
    err = float((layers[-1] - v).abs().max())
    h = encode(model, wave)
    if (
        not np.array_equal(h[:, : N * D], layers[DEPTH - 1].flatten(1).cpu().numpy())
        or err > 1e-4
    ):
        raise ValueError(("tap", err))
    print("reference check", err, h.shape, flush=True)


def read(p):
    return np.memmap(
        CACHE / p / "act38.bin",
        mode="r",
        dtype="f2",
        shape=(len(index(p)["chunks"]), SIZE),
    )


def write(p, model, batch):
    n = len(index(p)["chunks"])
    root = CACHE / p
    final = root / "act38.bin"
    size = SIZE * 2
    if final.exists():
        if final.stat().st_size != n * size:
            raise ValueError("file size")
        return
    wav = np.memmap(root / "pcm.bin", mode="c", dtype="f").reshape(-1, 160000)
    if len(wav) != n:
        raise ValueError("pcm length")
    tmp = final.with_suffix(".part")
    begin = tmp.stat().st_size // size if tmp.is_file() else 0
    start = time.time()
    print(p, n, begin, time.strftime("%T"), flush=True)
    with tmp.open("ab") as f:
        f.truncate(begin * size)
        for i in range(begin, n, batch):
            raw = encode(model, wav[i : i + batch])
            h = raw.astype("f2")
            if not np.isfinite(h).all():
                raise ValueError("invalid representation")
            h.tofile(f)
            done = i + len(h)
            if i == begin or (i - begin) % (24 * batch) == 0 or done == n:
                print(
                    p,
                    done,
                    n,
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    if tmp.stat().st_size != size * n:
        raise ValueError("frame shape")
    tmp.replace(final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = Specialist("beats", args.device)
    check(model)
    for name in args.parts:
        write(name, model, args.batch)
