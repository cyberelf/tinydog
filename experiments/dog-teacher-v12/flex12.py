"""Frozen text-conditioned FlexSED frames using local PyTorch ops.

Implements only inference on fixed-length 16 kHz blocks with 40 ms frames.
The CLAP text projections are calculated separately, once per prompt.
See https://github.com/JHU-LCAP/FlexSED for model description and citation.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from canine import read_ckpt, save_tracks
from fit12 import M
from halfgrid import counts, locations, pooling
from prompts12 import HASH as TEXT_HASH
from prompts12 import WORDS
from scene11 import summarize
from specialist import dense
from torch.nn import functional as F

SOURCE = "Higobeatz/FlexSED"
REV = "eefe52b7ad686a9bc9f1f5dd0803e2c52171e128"
HASH = "5ec9a9b67ae3e612810ce150de06cd517ff7c8b1c640ba39a1422aa1e9040c32"
SETS = {
    "de12": (),
    "flex12": (0, 1, 2, 3, 4, 5, 6, 7),
    "flexphrase12": (10, 11, 12, 13, 14, 15, 16, 17),
    "flexprobe12": tuple(range(len(WORDS))),
}


def norm(x, w, k):
    return F.layer_norm(x, (768,), w[k + ".weight"], w[k + ".bias"], 1.0e-6)


def step(x, w, k, aux=None):
    b, t, d = x.shape
    y = norm(x, w, k + "norm1")
    if aux is not None:
        gain, mix, bias, scale, gate, shift = aux
        y = (1 + gain) * y + bias
    q, k1, v = (
        dense(y, w, k + "attn.qkv")
        .reshape(b, t, 3, 12, 64)
        .permute(2, 0, 3, 1, 4)
        .unbind()
    )
    h = F.scaled_dot_product_attention(q, k1, v).transpose(1, 2).reshape(b, t, d)
    out = dense(h, w, k + "attn.proj")
    x = x + (out if aux is None else out * mix)
    y = norm(x, w, k + "norm2")
    if aux is not None:
        y = (1 + scale) * y + shift
    out = dense(F.gelu(dense(y, w, k + "mlp.fc1")), w, k + "mlp.fc2")
    return x + (out if aux is None else out * gate)


class Flex:
    def __init__(
        self, folder, device, queries=SETS["flex12"], text=M / "text12.pt", group=4
    ):
        self.device = device
        self.dt = torch.float16 if device == "mps" else torch.float32
        self.group = group
        self.queries = queries
        raw = read_ckpt(Path(folder) / "flexsed.pt", HASH)["model"]
        self.front = {
            k.removeprefix("encoder."): v.float()
            for k, v in raw.items()
            if k.startswith(("encoder.front_end.", "encoder.init_bn."))
        }
        self.w = {
            k: v.to(device, self.dt)
            for k, v in raw.items()
            if not k.startswith(("encoder.front_end.", "encoder.init_bn."))
        }
        if queries:
            tx = torch.load(text, map_location="cpu", weights_only=True)
            assert tx["sha256"] == TEXT_HASH and tuple(tx["words"]) == WORDS
            self.condition(tx["projection"][list(queries)])

    def condition(self, query):
        w = self.w
        z = query.to(self.device, self.dt)
        h = dense(F.silu(dense(z, w, "decoder.cls_embed.0")), w, "decoder.cls_embed.2")
        self.aux = []
        for i in range(6):
            name = f"decoder.blocks.{i}.adaln"
            values = dense(h, w, name).chunk(6, dim=-1)
            self.aux.append(
                [torch.tanh(1 - x) if j in (1, 4) else x for j, x in enumerate(values)]
            )

    def mel(self, wave):
        w = self.front
        y = torch.as_tensor(wave).float()
        y = y / (y.abs().amax(1, keepdim=True) + 1e-9)
        spec = torch.stft(
            y,
            512,
            160,
            512,
            window=w["front_end.0.spectrogram.window"],
            center=True,
            return_complex=True,
        ).abs()
        m = spec.transpose(1, 2) @ w["front_end.0.mel_scale.fb"]
        m = 20 * torch.log10(m.clamp_min(1e-10))
        m = torch.maximum(m, m.amax((1, 2), keepdim=True) - 120)
        a, b, c, d = [
            w["init_bn.1." + k]
            for k in ("running_mean", "running_var", "weight", "bias")
        ]
        return (
            ((m - a) * torch.rsqrt(b + 1e-5) * c + d)
            .transpose(1, 2)
            .unsqueeze(1)
            .contiguous()
        )

    def encode(self, wave):
        w = self.w
        v = self.mel(wave).to(self.device, self.dt)
        stem = "encoder.patch_embed.proj."
        y = F.conv2d(v, w[stem + "weight"], w[stem + "bias"], stride=(64, 4))
        y = (
            y
            + w["encoder.time_pos_embed"][:, :, :, : y.size(-1)]
            + w["encoder.freq_pos_embed"]
        )
        x = y.flatten(2).transpose(1, 2)
        for i in range(6):
            x = step(x, w, f"encoder.blocks.{i}.")
        return x

    def decode(self, x, lo, hi, hidden=False):
        w = self.w
        b, t, d = x.shape
        nq = hi - lo
        y = x[:, None].expand(-1, nq, -1, -1).reshape(b * nq, t, d)
        for i, cond in enumerate(self.aux):
            gates = [q[lo:hi].repeat(b, 1).unsqueeze(1) for q in cond]
            y = step(y, w, f"decoder.blocks.{i}.", gates)
        y = norm(y, w, "decoder.norm")
        if hidden:
            return y.reshape(b, nq, t, d)
        return dense(y, w, "decoder.sed_head").reshape(b, nq, t).transpose(1, 2)

    @torch.inference_mode()
    def __call__(self, w):
        x = self.encode(w)
        n = len(self.queries)
        if not n:
            return x.float().cpu().numpy()
        return (
            torch.cat(
                [
                    self.decode(x, i, min(n, i + self.group))
                    for i in range(0, n, self.group)
                ],
                dim=-1,
            )
            .float()
            .cpu()
            .numpy()
        )


def track(p, k):
    n = index(p)["files"][-1][3]
    f = CACHE / p / (k + ".bin")
    d = len(SETS[k]) or 768
    if f.stat().st_size != n * d * 2:
        raise ValueError((p, k))
    return np.memmap(f, mode="r", dtype="f2", shape=(n, d))


def summary(p, k):
    files = index(p)["files"]
    x = track(p, k)
    half = pooling(files, x, ("mean", "max", "std", "edges"))
    lens = counts(files)
    g, _ = locations(lens)
    i = np.flatnonzero(g[1:] == g[:-1])
    prev = np.maximum(i - 1, 0)
    after = np.minimum(i + 2, len(g) - 1)
    near = np.column_stack(
        [
            np.where(g[prev] == g[i], prev, i),
            i,
            i + 1,
            np.where(g[after] == g[i], after, i + 1),
        ]
    )
    assert np.all(g[near] == g[i, None])
    scene = summarize(half, g)
    local = np.column_stack(
        [
            half[near].reshape(len(i), -1),
            np.maximum(half[i], half[i + 1]),
            scene[g[i], : 3 * x.shape[1]],
        ]
    )
    for label, v in [("scene", scene), ("window", local)]:
        assert np.isfinite(v).all()
        np.save(CACHE / p / (k + label + ".npy"), v.astype("f"))
    return half


def extract(parts, key, folder, device, bs, group):
    net = Flex(folder, device, SETS[key], group=group)
    for p in parts:
        save_tracks(net, key, p, bs)
        if key != "de12":
            summary(p, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+")
    parser.add_argument("--key", choices=SETS, default="flex12")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--assets", default=Path("models"), type=Path)
    parser.add_argument("--batch", default=5, type=int)
    parser.add_argument("--group", default=4, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    extract(args.parts, args.key, args.assets, args.device, args.batch, args.group)
