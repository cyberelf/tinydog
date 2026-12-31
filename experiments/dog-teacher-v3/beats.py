"""Frozen MLX inference for BEATs iter3+ AS2M (cpt2). The trained temporal head is separate."""

import hashlib
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from data import ROOT, load

URL = "https://huggingface.co/camenduru/beats/resolve/6e898b79eed92c81c4bb43a21f52fc39f4f849f0/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
HASH = "e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c"


def checkpoint():
    p = Path("beats.pt")
    if not p.exists():
        import requests

        with (
            requests.get(URL, stream=True, timeout=(15, 180)) as response,
            p.with_suffix(".download").open("wb") as h,
        ):
            response.raise_for_status()
            for buf in response.iter_content(1048576):
                h.write(buf)
        p.with_suffix(".download").rename(p)
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == HASH
    import torch

    ck = torch.load(str(p), map_location="cpu", weights_only=True)
    return ck["model"]


BUNDLE = ROOT / "encoder" / "beats-as2m.fp16.safetensors"


def adapt():
    w = {
        k: mx.array(t.numpy())
        for k, t in checkpoint().items()
        if not k.startswith("predictor.")
        and ("relative_attention_bias" not in k or "layers.0." in k)
    }
    v = w.pop("encoder.pos_conv.0.weight_v")
    g = w.pop("encoder.pos_conv.0.weight_g")
    # Fold weight normalization and remove the original audio tagging head.
    w["pos_kernel"] = (
        v * g / mx.sqrt(mx.sum(v * v, axis=(0, 1), keepdims=True))
    ).transpose(0, 2, 1)
    w["patch_kernel"] = w.pop("patch_embedding.weight").transpose(0, 2, 3, 1)
    return w


def pack():
    w = {k: v.astype(mx.float16) for k, v in adapt().items()}
    BUNDLE.parent.mkdir(exist_ok=True)
    mx.save_safetensors(str(BUNDLE), w)
    print(
        "Pretrained encoder",
        sum(t.size for t in w.values()),
        "parameters",
        BUNDLE.stat().st_size,
        "bytes",
    )


class Encoder:
    def __init__(self, half=True, mirror=False, long=False):
        self.mirror = mirror
        assert not (mirror and long)
        self.length = 96 if long else (80 if mirror else 48)
        self.dtype = mx.float16 if half else mx.float32
        w = mx.load(str(BUNDLE)) if half and BUNDLE.exists() else adapt()
        self.pos = w["pos_kernel"].astype(self.dtype)
        if self.length == 48:
            self.pos = self.pos[:, 17:112]
        self.patch = w["patch_kernel"].astype(self.dtype)
        delta = np.arange(self.length)[None, :] - np.arange(self.length)[:, None]
        # BEATs has 160 buckets per direction. Half are linear, the rest logarithmic.
        d = abs(delta)
        far = 80 + (np.log(np.maximum(d, 80) / 80) / np.log(800 / 80) * 80).astype(int)
        ind = np.where(d < 80, d, np.minimum(far, 159)) + 160 * (delta > 0)
        self.bias = (
            w["encoder.layers.0.self_attn.relative_attention_bias.weight"][
                mx.array(ind)
            ]
            .transpose(2, 0, 1)
            .astype(self.dtype)
        )
        self.w = {k: v.astype(self.dtype) for k, v in w.items()}
        mx.eval(self.w, self.pos, self.bias, self.patch)

    def __call__(self, fbank):
        w = self.w

        def linear(x, k):
            return mx.addmm(w[k + ".bias"], x, w[k + ".weight"].T)

        def norm(x, k):
            return mx.fast.layer_norm(x, w[k + ".weight"], w[k + ".bias"], 1.0e-5)

        b = fbank.shape[0]
        n = self.length
        x = mx.conv2d(
            fbank.astype(self.dtype)[..., None], self.patch, stride=16
        ).reshape(b, n, 512)
        x = linear(norm(x, "layer_norm"), "post_extract_proj")
        pos = (
            mx.conv1d(x, self.pos, padding=47 if n == 48 else 64, groups=16)[:, :n]
            + w["encoder.pos_conv.0.bias"]
        )
        x = norm(x + nn.gelu(pos), "encoder.layer_norm")
        outputs = []
        for j in range(12):
            layer = f"encoder.layers.{j}."
            att = layer + "self_attn."

            def qkv(k, x=x, att=att):
                return (
                    linear(x, att + k + "_proj")
                    .reshape(b, n, 12, 64)
                    .transpose(0, 2, 1, 3)
                )

            q, k, v = qkv("q"), qkv("k"), qkv("v")
            gate = mx.sigmoid(
                linear(q, att + "grep_linear").reshape(b, 12, n, 2, 4).sum(-1)
            )
            mask = (
                2.0 + gate[..., :1] * (gate[..., 1:] * w[att + "grep_a"] - 1.0)
            ) * self.bias
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            mix = linear(a.transpose(0, 2, 1, 3).reshape(b, n, 768), att + "out_proj")
            x = norm(x * (24.0**0.25) + mix, layer + "self_attn_layer_norm")
            h = linear(nn.gelu(linear(x, layer + "fc1")), layer + "fc2")
            x = norm(x * (24.0**0.25) + h, layer + "final_layer_norm")
            if j in (3, 6, 9, 11):
                outputs.append(x.reshape(b, n // 8, 8, 768).astype(mx.float32).mean(2))
        return (
            mx.stack(outputs, axis=2)[:, 2:8]
            if self.mirror
            else mx.stack(outputs, axis=2)
        )


def mirror_fbank(w):
    # Add 310 ms of mirrored audio on each side. No waveform outside the second is used.
    from fbank import batch

    return batch(np.pad(w, ((0, 0), (4960, 4960)), mode="reflect"))[:, :160].numpy()


def extract(model, split):
    x = load(split, "pcm" if model.mirror else "fbank")
    now = time.time()
    out = np.lib.format.open_memmap(
        split + ("_mirror.npy" if model.mirror else "_beats.npy"),
        mode="w+",
        dtype="float16",
        shape=(len(x), 6, 4, 768),
    )
    for i in range(0, len(x), 64):
        a = np.asarray(
            model(
                mx.array(mirror_fbank(x[i : i + 64]) if model.mirror else x[i : i + 64])
            )
        )
        if not np.isfinite(a).all():
            raise ValueError("BEATs nonfinite")
        out[i : i + 64] = a
        if i % 1024 == 0:
            print(split, i, len(x), round(time.time() - now, 2), flush=True)
    out.flush()
    print(split, "done", time.time() - now, flush=True)


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
        sys.exit(0)
    encoder = Encoder(mirror="--mirror" in sys.argv)
    for q in sys.argv[1:]:
        if q != "--mirror":
            extract(encoder, q)
