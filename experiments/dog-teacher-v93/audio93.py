"""Audio-only inference for the PE-A-Frame checkpoint on Apple Silicon.

One example at a time with only the sub-frame tail padded. No cross-recording
attention. The DAC uses full-precision convolution and non-linearities.
"""

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from scipy.signal import resample_poly


def resample(wave):
    x = np.asarray(wave, dtype="f")
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("audio")
    return resample_poly(x, 3, 1).astype("f")


def prepared(wave):
    a = resample(wave)
    return np.pad(a, (0, (-len(a)) % 1920), mode="reflect")


def checkpoint(path):
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            if k.startswith(("audio_encoder.", "audio_head.")):
                yield k, f.get_tensor(k)


class Audio:
    def __init__(self, items, config, precision="full"):
        self.layers = config["num_hidden_layers"]
        self.heads = config["num_attention_heads"]
        self.hdim = config["head_dim"]
        self.eps = float(config["rms_norm_eps"])
        self.theta = float(config["rope_parameters"]["rope_theta"])
        self.step = config["dac_config"]["downsampling_ratios"]
        if (
            np.prod(self.step) != 1920
            or config["hidden_size"] != self.heads * self.hdim
            or config["num_key_value_heads"] != self.heads
        ):
            raise ValueError("architecture")
        self.dtype = {"full": mx.float32, "mixed": mx.float16}[precision]
        self.w = {}
        for name, a in items:
            name = name.removeprefix("audio_encoder.")
            if name in self.w:
                raise ValueError("weight collision")
            x = mx.array(a)
            if a.ndim == 3 and name.endswith(".weight"):
                x = x.transpose(0, 2, 1)
            if name.endswith(".alpha"):
                x = x.transpose(0, 2, 1)
            if name.startswith("layers.") and a.ndim == 2:
                x = x.astype(self.dtype)
            mx.eval(x)
            self.w[name] = x

    def dense(self, x, key):
        w = self.w[key + ".weight"]
        z = x.astype(w.dtype) @ w.T
        bias = self.w.get(key + ".bias")
        if bias is not None:
            z = z + bias
        return z

    def conv(self, x, key, stride=1, dilation=1, padding=None):
        w = self.w[key + ".weight"]
        if padding is None:
            padding = ((w.shape[1] - 1) * dilation) // 2
        if w.shape[1] == 1:
            y = x @ w[:, 0, :].T
        else:
            y = mx.conv1d(x, w, stride=stride, dilation=dilation, padding=padding)
        return y + self.w[key + ".bias"]

    def snake(self, x, k):
        a = self.w[k + ".alpha"]
        q = mx.sin(x * a)
        return x + q * q / (a + 1.0e-9)

    def codec(self, t):
        k = "embedder.dac_encoder."
        x = self.conv(t, k + "conv1")
        for j, stride in enumerate(self.step):
            base = k + f"block.{j}."
            for number, dilation in enumerate((1, 3, 9), start=1):
                p = base + f"res_unit{number}."
                a = self.conv(
                    self.snake(x, p + "snake1"), p + "conv1", dilation=dilation
                )
                x = x + self.conv(self.snake(a, p + "snake2"), p + "conv2")
                # Avoid retaining multiple full-rate activations.
                if j < 2:
                    mx.eval(x)
            x = self.conv(
                self.snake(x, base + "snake1"),
                base + "conv1",
                stride=stride,
                padding=(stride + 1) // 2,
            )
            mx.eval(x)
        x = self.conv(self.snake(x, k + "snake1"), k + "conv2")
        z = self.conv(x, "embedder.bottleneck")
        return self.dense(z, "embedder.data_proj")

    def patch(self, x):
        w = self.w["patch_embedder.class_embedding"]
        y = mx.concatenate([mx.broadcast_to(w, (len(x), 1, x.shape[-1])), x], 1)
        a = y
        for i in (1, 2):
            s = f"patch_embedder.resnet_block.block{i}."
            g = s + "groupnorm."
            mean = mx.mean(a, axis=(1, 2), keepdims=True)
            centered = a - mean
            var = mx.mean(centered * centered, axis=(1, 2), keepdims=True)
            b = centered * mx.rsqrt(var + 1.0e-5)
            z = b * self.w[g + "weight"] + self.w[g + "bias"]
            a = self.conv(z * mx.sigmoid(z), s + "project")
        return y + a

    def layer(self, x, i):
        p = f"layers.{i}."
        a = p + "self_attn."

        def rms(t, key):
            return mx.fast.rms_norm(
                t.astype(mx.float32), self.w[key + ".weight"], self.eps
            )

        z = rms(x, p + "input_layernorm")

        def reshape(key):
            f = self.dense(z, a + key + "_proj").reshape(
                x.shape[0], x.shape[1], self.heads, self.hdim
            )
            if key != "v":
                f = rms(f, a + key + "_norm").transpose(0, 2, 1, 3)
                f = mx.fast.rope(
                    f, self.hdim, traditional=True, base=self.theta, scale=1.0, offset=0
                )
            else:
                f = f.transpose(0, 2, 1, 3)
            return f.astype(self.dtype)

        q, k, v = [reshape(key) for key in ("q", "k", "v")]
        a1 = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hdim ** (-0.5))
        x = x + self.dense(
            a1.transpose(0, 2, 1, 3).reshape(x.shape), a + "o_proj"
        ).astype(mx.float32)
        m = p + "mlp."
        h = rms(x, p + "post_attention_layernorm")
        u = self.dense(h, m + "gate_proj").astype(mx.float32)
        out = u * mx.sigmoid(u) * self.dense(h, m + "up_proj").astype(mx.float32)
        return x + self.dense(out, m + "down_proj").astype(mx.float32)

    def acoustic(self, x, taps=()):
        x = self.patch(x)
        cache = {}
        for i in range(self.layers):
            x = self.layer(x, i)
            if i + 1 in taps:
                cache[i + 1] = x[:, 1:]
            if i % 6 == 5:
                mx.eval(x)
        x = mx.fast.rms_norm(x, self.w["norm.weight"], self.eps)
        x = self.dense(x[:, 1:], "output")
        z = mx.fast.layer_norm(
            x,
            self.w["audio_head.layer_norm.weight"],
            self.w["audio_head.layer_norm.bias"],
            1.0e-6,
        )
        y = self.dense(z, "audio_head.proj")
        mx.eval(y)
        return y, cache

    def tiled(self, inp, step=200, halo=12):
        # 21826 original samples in the DAC receptive field. Whole-frame halo
        # preserves stride phase. All normalization and attention are global.
        total = inp.shape[1] // 1920
        chunks = []
        for a in range(0, total, step):
            b = min(total, a + step)
            left = max(0, a - halo)
            right = min(total, b + halo)
            part = self.codec(inp[:, left * 1920 : right * 1920])
            x = part[:, a - left : b - left]
            mx.eval(x)
            chunks.append(x)
        return mx.concatenate(chunks, axis=1)

    def run(self, pcm, taps=()):
        if pcm.ndim != 2 or pcm.shape[1] % 1920:
            raise ValueError("frame shape")
        inp = mx.array(pcm.astype("f", copy=False))[:, :, None]
        x = self.tiled(inp)
        y, ctx = self.acoustic(x, taps=taps)
        if y.shape[1] != pcm.shape[1] // 1920:
            raise ValueError("grid")
        return np.asarray(y), {k: np.asarray(v) for k, v in ctx.items()}
