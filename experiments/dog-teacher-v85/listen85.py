"""AF-Whisper frame states without token generation or a language model."""

import numpy as np
import torch
from asset85 import STORE, verify
from speech29 import Bank
from transformers import WhisperConfig, WhisperFeatureExtractor

TAPS = (8, 16, 24, 32)
WIDTH = 1280
DIM = len(TAPS) * WIDTH


class Mel(Bank):
    def __init__(self):
        self.standard = WhisperFeatureExtractor(
            feature_size=128, sampling_rate=16000, chunk_length=30
        )
        self.f = torch.tensor(self.standard.mel_filters.T.copy(), dtype=torch.float32)
        self.win = torch.hann_window(400)

    def reference(self, signal):
        return self.standard(
            [a for a in signal], sampling_rate=16000, return_tensors="pt"
        ).input_features


def config(store=STORE):
    cfg = WhisperConfig.from_json_file(str(verify("config", store)))
    if (
        cfg.d_model,
        cfg.encoder_layers,
        cfg.encoder_attention_heads,
        cfg.num_mel_bins,
    ) != (1280, 32, 20, 128):
        raise ValueError("encoder")
    return cfg


class Reference:
    def __init__(self, path, store=STORE):
        from safetensors.torch import load_file
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        cfg = config(store)
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            net = WhisperEncoder(cfg)
        net.load_state_dict(load_file(str(path)), strict=True, assign=True)
        self.net = net.float().eval()

    @torch.inference_mode()
    def infer(self, x):
        outputs = self.net(x.float(), output_hidden_states=True, return_dict=True)
        return (
            torch.cat([outputs.hidden_states[i][:, :500] for i in TAPS], -1)
            .numpy()
            .copy()
        )


class Metal:
    def __init__(self, path, precision):
        import mlx.core as mx

        mx.set_cache_limit(320 * 1024**2)
        self.dtype = {"full": mx.float32, "mixed": mx.float16, "half": mx.float16}[
            precision
        ]
        self.acc = mx.float16 if precision == "half" else mx.float32
        self.w = {k: v.astype(self.dtype) for k, v in mx.load(str(path)).items()}
        mx.eval(self.w)
        if len(self.w) != 487:
            raise ValueError("weights")

    def infer(self, x):
        import mlx.core as mx
        from mlx.nn import gelu

        w = self.w
        x = mx.array(x.numpy()).transpose(0, 2, 1).astype(self.dtype)

        def layer(a, p):
            return mx.fast.layer_norm(
                a,
                w[p + ".weight"].astype(self.acc),
                w[p + ".bias"].astype(self.acc),
                1.0e-5,
            ).astype(self.dtype)

        def project(a, p):
            z = a @ w[p + ".weight"].T
            return z + w[p + ".bias"] if p + ".bias" in w else z

        for i in (1, 2):
            p = f"conv{i}"
            x = gelu(
                mx.conv1d(x, w[p + ".weight"].transpose(0, 2, 1), stride=i, padding=1)
                + w[p + ".bias"]
            )
        x = (x + w["embed_positions.weight"]).astype(self.acc)
        b, n, d = x.shape
        taps = []
        for j in range(32):
            p = f"layers.{j}."
            u = layer(x, p + "self_attn_layer_norm")
            q, k, v = [
                project(u, p + "self_attn." + name + "_proj")
                .reshape(b, n, 20, 64)
                .transpose(0, 2, 1, 3)
                for name in "qkv"
            ]
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            x = x + project(
                y.transpose(0, 2, 1, 3).reshape(b, n, d), p + "self_attn.out_proj"
            ).astype(self.acc)
            h = layer(x, p + "final_layer_norm")
            x = x + project(gelu(project(h, p + "fc1")), p + "fc2").astype(self.acc)
            if j + 1 in TAPS:
                taps.append((layer(x, "layer_norm") if j == 31 else x)[:, :500])
        out = mx.concatenate(taps, axis=-1).astype(mx.float32)
        mx.eval(out)
        return np.array(out)
