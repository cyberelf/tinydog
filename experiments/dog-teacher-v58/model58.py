"""Local inference for a fixed FineLAP release. No downloaded code is run."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from prompts12 import WORDS
from safetensors.torch import load_file
from torch.nn import functional as F

REV = "b419aa22947d29907a5567f21b81bf3b39a40449"
SHA = "13b9646c9f9d48513c0145bed75e654179e83f0fd8d49ed4ffc5d6b8f3353fb4"
URL = "https://huggingface.co/AndreasXi/FineLAP/resolve/" + REV + "/model.safetensors"
ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
EXTRA = (
    "Meow",
    "Purr",
    "Caterwaul",
    "Hiss",
    "Dishes, pots, and pans",
    "Cutlery, silverware",
    "Water",
    "Running water",
    "Door",
    "Knock",
    "Footsteps",
    "Wind noise (microphone)",
    "Rustling leaves",
    "Bird vocalization, bird call, bird song",
    "Breathing",
    "Animal vocalization",
)
# Keep repeated queries for consistency checks only. Probes and classifiers
# select the first occurrence of each string.
TERMS = WORDS + EXTRA
PHRASES = list(TERMS) + ["The sound of " + s.lower() for s in TERMS]


UNIQUE = [i for i, w in enumerate(PHRASES) if PHRASES.index(w) == i]


def weights(folder):
    path = folder / "fine58" / "model.safetensors"
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected FineLAP release")
    return load_file(path)


def sub(w, key):
    return {k[len(key) + 1 :]: t for k, t in w.items() if k.startswith(key + ".")}


def fc(x, w, name):
    return F.linear(x, w[name + ".weight"], w[name + ".bias"])


def project(x, w, name):
    return F.normalize(fc(F.relu(fc(x, w, name + ".0")), w, name + ".2"), dim=-1)


@torch.inference_mode()
def text(w, folder):
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

    token = RobertaTokenizerFast.from_pretrained(folder / "clap", local_files_only=True)
    cfg = RobertaConfig(
        vocab_size=50265,
        max_position_embeddings=514,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    model = RobertaModel(cfg, add_pooling_layer=False)
    model.load_state_dict(sub(w, "text_encoder"), strict=True, assign=True)
    model.eval()

    def run(words):
        ids = token(words, return_tensors="pt", padding=True)
        if not (ids.input_ids[:, 0] == 0).all():
            raise ValueError("CLS")
        y = model(
            input_ids=ids.input_ids, attention_mask=ids.attention_mask
        ).last_hidden_state[:, 0]
        return project(y, w, "global_text_proj")

    r = run(PHRASES)
    torch.testing.assert_close(r[:1], run(PHRASES[:1]), atol=2e-5, rtol=1e-4)
    return r.contiguous()


def mel(wave):
    from torchaudio.compliance.kaldi import fbank

    if wave.shape[1:] != (160000,):
        raise ValueError("use 10 s, 16 kHz blocks")
    data = []
    for y in torch.from_numpy(wave):
        m = fbank(
            (y - y.mean())[None, :],
            sample_frequency=16000,
            frame_shift=10,
            num_mel_bins=128,
            use_energy=False,
            htk_compat=True,
            window_type="hanning",
            dither=0.0,
        )
        if m.shape != (998, 128):
            raise ValueError(m.shape)
        data.append(F.pad(m, (0, 0, 0, 26)))
    return (torch.stack(data) + 4.268) / 9.138


def norm(x, w, name):
    return F.layer_norm(x, (768,), w[name + ".weight"], w[name + ".bias"], 1e-6)


@torch.inference_mode()
def reference(m, w):
    a = sub(w, "audio_encoder.model")
    z = F.conv2d(
        m[:, None],
        a["local_encoder.proj.weight"],
        a["local_encoder.proj.bias"],
        stride=16,
    )
    z = z.flatten(2).transpose(1, 2) + a["fixed_positional_encoder.positions"][:, :512]
    z = norm(torch.cat([a["extra_tokens"].expand(len(m), -1, -1), z], 1), a, "pre_norm")
    for j in range(12):
        p = f"blocks.{j}."
        q, k, v = (
            fc(z, a, p + "attn.qkv").view(len(m), 513, 3, 12, 64).permute(2, 0, 3, 1, 4)
        )
        y = (q * 0.125 @ k.transpose(-2, -1)).softmax(-1) @ v
        z = norm(
            z + fc(y.transpose(1, 2).reshape(len(m), 513, 768), a, p + "attn.proj"),
            a,
            p + "norm1",
        )
        z = norm(
            z + fc(F.gelu(fc(z, a, p + "mlp.fc1")), a, p + "mlp.fc2"), a, p + "norm2"
        )
    return pool(z)


def pool(z):
    return torch.cat([z[:, :1], z[:, 1:].reshape(len(z), 64, 8, 768).mean(2)], 1)


class Metal:
    def __init__(self, w, half=True):
        import mlx.core as mx

        mx.set_cache_limit(380 * 1024**2)
        self.dtype = mx.float16 if half else mx.float32
        self.w = {
            k: mx.array(u.numpy()).astype(self.dtype)
            for k, u in sub(w, "audio_encoder.model").items()
        }
        mx.eval(self.w)

    def __call__(self, m):
        import mlx.core as mx
        from mlx.nn import gelu

        w = self.w

        def ln(x, name):
            return mx.fast.layer_norm(x, w[name + ".weight"], w[name + ".bias"], 1e-6)

        def linear(x, name):
            return x @ w[name + ".weight"].T + w[name + ".bias"]

        x = mx.array(m.numpy()).astype(self.dtype)
        x = (
            x.reshape(len(m), 64, 16, 8, 16)
            .transpose(0, 1, 3, 2, 4)
            .reshape(len(m), 512, 256)
        )
        x = (
            x @ w["local_encoder.proj.weight"].reshape(768, -1).T
            + w["local_encoder.proj.bias"]
        )
        x += w["fixed_positional_encoder.positions"][:, :512]
        x = ln(
            mx.concatenate(
                [mx.broadcast_to(w["extra_tokens"], (len(m), 1, 768)), x], 1
            ),
            "pre_norm",
        )
        for j in range(12):
            p = f"blocks.{j}."
            h = linear(x, p + "attn.qkv").reshape(len(m), 513, 3, 12, 64)
            q, k, v = [h[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            y = y.transpose(0, 2, 1, 3).reshape(len(m), 513, 768)
            x = ln(x + linear(y, p + "attn.proj"), p + "norm1")
            x = ln(
                x + linear(gelu(linear(x, p + "mlp.fc1")), p + "mlp.fc2"), p + "norm2"
            )
        return pool(torch.from_numpy(np.array(x.astype(mx.float32))))


class Heads:
    def __init__(self, w, v):
        self.w = {
            k: x
            for k, x in w.items()
            if not k.startswith(("audio_encoder.", "text_encoder."))
        }
        self.v = v
        layer = torch.nn.TransformerEncoderLayer(1024, 8, 4096, batch_first=True)
        self.layers = torch.nn.TransformerEncoder(layer, 2).eval()
        self.layers.load_state_dict(
            sub(w, "local_audio_proj.1"), strict=True, assign=True
        )

    @torch.inference_mode()
    def __call__(self, u):
        w = self.w
        dense = F.normalize(self.layers(fc(u[:, 1:], w, "local_audio_proj.0")), dim=-1)
        scene = project(u[:, 0], w, "global_audio_proj")
        cell = (dense @ self.v.T) / w["temp_local"] + w["b_local"]
        tag = (scene @ self.v.T) / w["temp_global"] + w["b_global"]
        return dict(cell=cell, scene=tag, local=dense, raw=u[:, 1:], global_audio=scene)
