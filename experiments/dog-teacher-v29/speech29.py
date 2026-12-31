"""Audio-only features. No decoder, transcript, tokenizer or language prompt."""

import argparse
import json
import time

import numpy as np
import torch
from assets29 import RES, STORE, verify
from learning import save
from safetensors import safe_open
from torch.nn import functional as F

TAPS = (3, 6, 9, 12)
DIM = 768 * len(TAPS)


def weights():
    with safe_open(str(verify("network")), framework="pt", device="cpu") as r:
        return {
            k.removeprefix("model.encoder."): r.get_tensor(k)
            for k in r.keys()  # noqa: SIM118
            if k.startswith("model.encoder.")
        }


class Bank:
    def __init__(self):
        self.f = torch.tensor(json.loads(verify("mel").read_text())["mel_filters"])
        self.win = torch.hann_window(400)

    def encode(self, a):
        if a.ndim != 2 or a.shape[1] != 160000:
            raise ValueError("expected 10 s audio at 16 kHz")
        # After t=10 s and one extra STFT frame the next 20 seconds are zero.
        source = F.pad(torch.as_tensor(a, dtype=torch.float32), (0, 320))
        x = torch.stft(source, 400, 160, window=self.win, return_complex=True)[
            :, :, :-1
        ]
        spec = (self.f @ x.abs().square()).clamp_min(1.0e-10).log10()
        spec = F.pad(spec, (0, 3000 - spec.shape[2]), value=-10.0)
        m = spec.amax((1, 2), keepdim=True)
        return (torch.maximum(spec, m - 8.0) + 4.0) / 4.0


class Standard:
    def __init__(self, w, device="cpu"):
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        config = WhisperConfig.from_json_file(str(verify("config")))
        with torch.device("meta"):
            net = WhisperEncoder(config)
        net.load_state_dict(w, strict=True, assign=True)
        self.net = net.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def infer(self, x):
        output = self.net(
            x.to(self.device), output_hidden_states=True, return_dict=True
        )
        return (
            torch.cat([output.hidden_states[i][:, :500] for i in TAPS], -1)
            .cpu()
            .numpy()
        )


class Metal:
    def __init__(self, w, low=False):
        import mlx.core as mx

        self.dtype = mx.float16 if low else mx.float32
        mx.set_cache_limit(580 * 1024**2)
        self.w = {k: mx.array(v.numpy()).astype(self.dtype) for k, v in w.items()}
        mx.eval(self.w)

    def infer(self, x):
        import mlx.core as mx
        from mlx.nn import gelu

        w = self.w
        a = mx.array(x.numpy()).transpose(0, 2, 1).astype(self.dtype)

        def conv(u, tag, stride):
            return gelu(
                mx.conv1d(
                    u, w[tag + ".weight"].transpose(0, 2, 1), padding=1, stride=stride
                )
                + w[tag + ".bias"]
            )

        def norm(u, key):
            return mx.fast.layer_norm(u, w[key + ".weight"], w[key + ".bias"], 1.0e-5)

        def linear(u, key):
            q = u @ w[key + ".weight"].T
            return q + w[key + ".bias"] if key + ".bias" in w else q

        a = conv(conv(a, "conv1", 1), "conv2", 2) + w["embed_positions.weight"]
        b, t, _ = a.shape
        values = []
        for j in range(12):
            base = "layers." + str(j) + "."
            v = norm(a, base + "self_attn_layer_norm")
            prefix = base + "self_attn."
            q, k, h = [
                linear(v, prefix + i + "_proj")
                .reshape(b, t, 12, 64)
                .transpose(0, 2, 1, 3)
                for i in ("q", "k", "v")
            ]
            y = mx.fast.scaled_dot_product_attention(q, k, h, scale=0.125)
            a = a + linear(
                y.transpose(0, 2, 1, 3).reshape(b, t, 768), prefix + "out_proj"
            )
            d = norm(a, base + "final_layer_norm")
            a = a + linear(gelu(linear(d, base + "fc1")), base + "fc2")
            if j + 1 in TAPS:
                values.append((norm(a, "layer_norm") if j == 11 else a)[:, :500])
        result = mx.concatenate(values, axis=-1).astype(mx.float32)
        mx.eval(result)
        return np.array(result)


def encoder(device, w):
    if device in ("mlx", "half"):
        return Metal(w, device == "half")
    return Standard(w, device)


def check(devices):
    from transformers import WhisperFeatureExtractor

    t = np.arange(160000) / 16000.0
    a = (
        0.04 * np.sin(2 * np.pi * t * (80 + t * 18))
        + 0.003 * np.random.default_rng(2903).normal(size=len(t))
    ).astype("f")[None, :]
    a[:, 65001:71111] = 0.0
    x = Bank().encode(a)
    m = WhisperFeatureExtractor.from_pretrained(str(STORE), local_files_only=True)
    v = m(a[0], sampling_rate=16000, return_tensors="pt").input_features
    mel = float((x - v).abs().max())
    print("frontend max error", mel, flush=True)
    if mel > 0.0001:
        raise ValueError("spectrogram")
    w = weights()
    saved = Standard(w).infer(v)
    out = {"mel": mel, "layers": list(TAPS), "comparisons": {}}
    for dev in devices:
        net = encoder(dev, w)
        for i in range(2):
            t = time.perf_counter()
            z = net.infer(x)
            dt = time.perf_counter() - t
            rel = [
                float(np.linalg.norm(v) / np.linalg.norm(b))
                for v, b in zip(
                    np.split(z - saved, 4, -1), np.split(saved, 4, -1), strict=True
                )
            ]
            print(dev, round(dt, 4), rel, flush=True)
        if not np.isfinite(z).all():
            raise ValueError("bad output")
        out["comparisons"][dev] = rel
        del net
    save(out, RES / "agreement29.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("devices", nargs="+", choices=["cpu", "mps", "mlx", "half"])
    torch.set_num_threads(2)
    check(ap.parse_args().devices)
