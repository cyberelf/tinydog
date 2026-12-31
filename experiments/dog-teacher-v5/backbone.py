"""Frozen frame encoders compatible with PretrainedSED's AudioSet Strong checkpoints."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import E, digest, loadjson
from safetensors.torch import load_file, save_file
from torchaudio.compliance.kaldi import get_mel_banks
from torchaudio.transforms import MelSpectrogram

ORIGINALS = {
    "atst": (
        "ATST-F",
        "fbf2577958e3648d55ee8cea7e0e5260c4505fb0c13964e1ec81bc367cee5eda",
    ),
    "passt": (
        "fpasst",
        "49b8d30f8d09ea92840d477df6092533cb86ecc7a2bc9e5c11d85e68233fb6ef",
    ),
}
NAMES = [
    "Dog",
    "Bark",
    "Bow-wow",
    "Yip",
    "Whimper (dog)",
    "Howl",
    "Growling",
    "Pant (dog)",
    "Animal",
    "Domestic animals, pets",
    "Cat",
    "Meow",
    "Speech",
    "Child speech, kid speaking",
    "Baby cry, infant cry",
    "Laughter",
    "Screaming",
    "Shout",
    "Music",
    "Bird",
]
IDX = [loadjson(E / "classes.json").index(k) for k in NAMES]


def pack(key):
    name, h = ORIGINALS[key]
    src = Path(name + ".pt")
    assert digest(src) == h
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    prefix = "model.atst." if key == "atst" else "model."
    w = {
        k[len(prefix) :]: v
        for k, v in ckpt.items()
        if k.startswith(prefix) and "mask_embed" not in k
    }
    for k in ("strong_head.weight", "strong_head.bias"):
        w[k] = ckpt[k][IDX]
    save_file(
        {k: v.half().contiguous() for k, v in w.items()},
        str(E / (key + ".safetensors")),
    )
    print(key, sum(x.numel() for x in w.values()), flush=True)


@lru_cache
def spec_atst():
    return MelSpectrogram(
        16000,
        n_fft=1024,
        win_length=1024,
        hop_length=160,
        f_min=60,
        f_max=7800,
        n_mels=64,
    )


@lru_cache
def spec_passt():
    return torch.hann_window(400), get_mel_banks(
        128, 512, 16000, 0, 7000, 100, -500, 1.0
    )[0]


def spectrum(wave, key):
    a = torch.as_tensor(wave, dtype=torch.float32)
    if key == "atst":
        spec = 10 * torch.log10(spec_atst()(a).clamp_min(1e-10))
        spec = torch.maximum(spec, spec.amax((-2, -1), keepdim=True) - 80).clamp(
            -50, 80
        )
        return ((spec + 79.6482) * (2 / (50.6842 + 79.6482)) - 1).unsqueeze(1)
    window, mel = spec_passt()
    a = F.conv1d(a[:, None], torch.tensor([[[-0.97, 1.0]]])).squeeze(1)
    u = torch.stft(a, 512, 160, 400, window, center=True, return_complex=True)
    energy = torch.view_as_real(u).square().sum(-1)
    return (((mel @ energy[:, :256]).clamp_min(1e-7).log() + 4.5) / 5).unsqueeze(1)


def tokens(x, key, w):
    n = x.shape[0]
    if key == "atst":
        patches = (
            x[:, 0, :, :1000]
            .reshape(n, 64, 250, 4)
            .transpose(1, 2)
            .reshape(n, 250, 256)
        )
        return (
            F.linear(
                patches,
                w["patch_embed.patch_embed.weight"],
                w["patch_embed.patch_embed.bias"],
            )
            + w["pos_embed"][:, 1:]
        )
    for j, stride in enumerate((2, 1, 2), 1):
        p = f"conv_in_{j}."
        x = F.gelu(
            F.conv2d(x, w[p + "weight"], w[p + "bias"], stride=stride, padding=1)
        )
    x = x.reshape(n, 16, 128, -1)
    x = F.conv2d(
        x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], padding=(0, 1)
    )[:, :, :, 1:251]
    x = x + w["time_new_pos_embed"] + w["freq_new_pos_embed"]
    cls = torch.cat([w["cls_token"], w["dist_token"]], dim=1) + w["new_pos_embed"]
    return torch.cat([cls.expand(n, -1, -1), x[:, :, 0].transpose(1, 2)], dim=1)


def transformer(x, w, key, early=False):
    def ln(a, k):
        return F.layer_norm(a, (768,), w[k + ".weight"], w[k + ".bias"], 1e-6)

    def fc(a, k):
        return F.linear(a, w[k + ".weight"], w.get(k + ".bias"))

    b, t, _ = x.shape
    for i in range(12):
        p = f"blocks.{i}."
        y = fc(ln(x, p + "norm1"), p + "attn.qkv").reshape(b, t, 3, 12, 64)
        q, k, v = y.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, 768)
        x = x + fc(h, p + "attn.proj")
        x = x + fc(F.gelu(fc(ln(x, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2")
        if early and i == 6:
            intermediate = x[:, -250:]
        if early and i == 10:
            return torch.cat([intermediate, x], dim=1)
    x = ln(x[:, -250:], "norm_frame" if key == "atst" else "norm")
    z = fc(x, "strong_head")
    return torch.cat((x, z), dim=-1)


class Encoder:
    def __init__(self, key, device="cpu"):
        self.key = key
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.w = {
            k: v.to(device=device, dtype=self.dtype)
            for k, v in load_file(str(E / (key + ".safetensors"))).items()
        }

    @torch.inference_mode()
    def __call__(self, wave):
        x = spectrum(wave, self.key).to(device=self.device, dtype=self.dtype)
        x = tokens(x, self.key, self.w)
        out = transformer(x, self.w, self.key)
        u = out.cpu().numpy().astype("float16", copy=False)
        if not np.isfinite(u).all():
            raise ValueError("non-finite features")
        return u


if __name__ == "__main__":
    torch.set_num_threads(4)
    for k in ORIGINALS:
        pack(k)
