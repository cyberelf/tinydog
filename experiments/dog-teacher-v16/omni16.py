"""Offline audio-only forward pass of Qwen2.5-Omni-7B Thinker in MLX.
Only local data tensors and the tokenizer are loaded. No free-form generation.
"""

import json
from pathlib import Path
import math
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer
from assets16 import RELEASES, sha
from mel16 import mel

A = "thinker.audio_tower."
L = "thinker.model."
SYSTEM = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
QUESTIONS = {
    "dog": "Is a dog audible anywhere in this recording, even quietly in the background? Answer yes or no.",
    "voice": "Do you hear a real dog barking, yelping, whining, growling or howling, even briefly? Ignore imitations by people and squeaky toys. Answer yes or no.",
    "broad": "Does any sound come from a dog or puppy, such as barking, whining, growling, howling, panting, breathing or licking? Consider faint background sounds too. Answer yes or no.",
    "cat": "Do you hear a cat meowing, hissing, purring or making other sounds? Answer yes or no.",
}
PAIRS = (("Yes", "No"), ("yes", "no"), (" Yes", " No"), (" yes", " no"))


def gelu(x):
    return (0.5 * x) * (1.0 + mx.erf(x * (0.5**0.5)))


def heads(x, d):
    n, t, _ = x.shape
    return x.reshape(n, t, -1, d).transpose(0, 2, 1, 3)


def combine(x):
    n, _, t, _ = x.shape
    return x.transpose(0, 2, 1, 3).reshape(n, t, -1)


def verify(path):
    for name, size, h in RELEASES.values():
        f = path / name
        if f.stat().st_size != size or sha(f) != h:
            raise ValueError("wrong file " + name)


class Thinker:
    def __init__(self, path, check=True):
        path = Path(path)
        if check:
            verify(path)
        weights = mx.load(str(path / "model.safetensors"))
        # BF16 convolutions and matmuls vary with batch shape. Keep the 4-bit
        # integer coefficients but accumulate the audio path in FP32.
        self.text_dtype = weights[L + "norm.weight"].dtype
        weights = {
            k: v.astype(mx.float32) if k.startswith(A) and v.dtype == mx.bfloat16 else v
            for k, v in weights.items()
        }
        self.w = weights
        self.cfg = json.loads((path / "config.json").read_text())["thinker_config"]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.dtype = weights[A + "conv1.weight"].dtype
        self.answers = [self.ids(word)[0] for pair in PAIRS for word in pair]
        if not all(len(self.ids(word)) == 1 for pair in PAIRS for word in pair):
            raise ValueError("multi-token answers")
        self.prefix = self.ids(
            "<|im_start|>system\n"
            + SYSTEM
            + "<|im_end|>\n<|im_start|>user\n<|audio_bos|>"
        )
        if self.prefix[-1] != 151647:
            raise ValueError("tokenizer mismatch")
        pos = np.arange(100, dtype="f")[:, None] * np.exp(
            np.arange(640, dtype="f") * (-math.log(10000.0) / 639)
        )
        self.pos = mx.array(
            np.column_stack([np.sin(pos), np.cos(pos)]), dtype=self.dtype
        )

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def linear(self, x, path, out=None):
        w, s, b = [self.w[path + "." + k] for k in ("weight", "scales", "biases")]
        if out is not None:
            w, s, b = w[out], s[out], b[out]
        v = mx.quantized_matmul(
            x, w, scales=s, biases=b, transpose=True, group_size=64, bits=4
        )
        bias = self.w.get(path + ".bias")
        return v if bias is None else v + bias

    def embed(self, ids):
        ix = mx.array(ids, dtype=mx.int32)
        return mx.dequantize(
            *[
                self.w[L + "embed_tokens." + k][ix]
                for k in ("weight", "scales", "biases")
            ],
            group_size=64,
            bits=4,
        )

    def norm(self, x, p):
        return mx.fast.layer_norm(x, self.w[p + ".weight"], self.w[p + ".bias"], 1.0e-5)

    def rms(self, x, p):
        return mx.fast.rms_norm(x, self.w[p + ".weight"], 1.0e-6)

    def conv(self, x, n, stride):
        k = A + "conv" + str(n)
        w = self.w[k + ".weight"].transpose(0, 2, 1)
        return gelu(mx.conv1d(x, w, stride=stride, padding=1) + self.w[k + ".bias"])

    def sound(self, h, collect=None):
        # The audio tower sees independent 2 s blocks with a shared sinusoid clock.
        t = len(h)
        m = (t + 199) // 200
        valid = (t + 1) // 2
        f = np.pad(h, ((0, 200 * m - t), (0, 0))).reshape(m, 200, 128)
        mask = (mx.arange(m * 200) < t).reshape(m, 200, 1)
        u = self.conv(mx.array(f, dtype=self.dtype), 1, 1) * mask
        z = self.conv(u, 2, 2) + self.pos
        active = (mx.arange(m * 100) < valid).reshape(m, 1, 1, 100)
        for j in range(32):
            p = A + "layers." + str(j) + "."
            x = self.norm(z, p + "self_attn_layer_norm")
            q, k, v = [
                heads(self.linear(x, p + "self_attn." + d + "_proj"), 64) for d in "qkv"
            ]
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=active)
            z = z + self.linear(combine(y), p + "self_attn.out_proj")
            a = self.norm(z, p + "final_layer_norm")
            z = z + self.linear(gelu(self.linear(a, p + "fc1")), p + "fc2")
            if collect is not None and j in (11, 22, 31):
                collect.append(z.reshape(-1, 1280)[:valid])
        state = z.reshape(-1, 1280)[: valid // 2 * 2].reshape(-1, 2, 1280).mean(axis=1)
        return self.linear(self.norm(state, A + "ln_post"), A + "proj")

    def language(self, x, collect=None):
        for j in range(28):
            p = L + "layers." + str(j) + "."
            y = self.rms(x, p + "input_layernorm")
            q, k, v = [
                heads(self.linear(y, p + "self_attn." + d + "_proj"), 128)
                for d in "qkv"
            ]

            # Without images or video, all three rotary position axes coincide.
            def rope(z):
                return mx.fast.rope(
                    z, 128, traditional=False, base=1.0e6, scale=1.0, offset=0
                )

            t = mx.fast.scaled_dot_product_attention(
                rope(q), rope(k), v, scale=128**-0.5, mask="causal"
            )
            x = x + self.linear(combine(t), p + "self_attn.o_proj")
            y = self.rms(x, p + "post_attention_layernorm")
            g = self.linear(y, p + "mlp.gate_proj")
            x = x + self.linear(
                g * mx.sigmoid(g) * self.linear(y, p + "mlp.up_proj"),
                p + "mlp.down_proj",
            )
            if collect is not None and j in (7, 15, 23):
                collect.append(x)
        return self.rms(x, L + "norm")

    def inputs(self, audio, questions):
        audio = audio.astype(self.text_dtype)
        pre = self.embed(self.prefix)
        prompt = []
        for question in questions:
            tail = self.ids(
                "<|audio_eos|>"
                + QUESTIONS[question]
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            prompt.append(mx.concatenate([pre, audio, self.embed(tail)], axis=0))
        n = max(len(r) for r in prompt)
        return mx.stack([mx.pad(r, [(0, n - len(r)), (0, 0)]) for r in prompt]), [
            len(r) - 1 for r in prompt
        ]

    def score(self, w, questions=("dog",), detail=False):
        a = self.sound(mel(w))
        x, last = self.inputs(a, questions)
        y = self.language(x)[mx.arange(len(questions)), mx.array(last)]
        logits = self.linear(
            y, "thinker.lm_head", None if detail else mx.array(self.answers)
        ).astype(mx.float32)
        best = []
        if detail:
            ids = np.array(mx.argmax(logits, axis=-1))
            best = [self.tok.decode([int(i)], skip_special_tokens=False) for i in ids]
            logits = logits[:, mx.array(self.answers)]
        alt = np.array(logits).reshape(len(questions), -1, 2)
        z = np.logaddexp.reduce(alt, axis=1)
        return z[:, 0] - z[:, 1], best
