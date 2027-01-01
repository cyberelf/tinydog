"""Fast synthetic checks of the codec, rotary convention and projection layers."""

import json

import mlx.core as mx
import numpy as np
import torch
from asset93 import STORE
from audio93 import Audio, prepared, resample
from transformers import AutoProcessor
from transformers.models.pe_audio.configuration_pe_audio import PeAudioEncoderConfig
from transformers.models.pe_audio.modeling_pe_audio import (
    PeAudioContrastiveHead,
    PeAudioEncoder,
)


def compare(tag, a, b, tol):
    y = np.asarray(a).astype("d")
    x = np.asarray(b).astype("d")
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError(tag)
    diff = float(abs(y - x).max())
    rel = float(np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-9))
    print(tag, y.shape, rel, diff, flush=True)
    if rel > tol:
        raise ValueError(tag)


@torch.inference_mode()
def test():
    c = json.loads((STORE / "config.json").read_text())["audio_config"]
    c.update(
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=3,
        intermediate_size=384,
    )
    c["dac_config"].update(encoder_hidden_size=8, hidden_size=128, codebook_dim=32)
    conf = PeAudioEncoderConfig(**c)
    conf._attn_implementation = "sdpa"
    torch.manual_seed(9307)
    net = PeAudioEncoder(conf).eval()
    head = PeAudioContrastiveHead(256, 64).eval()
    m = Audio(
        [
            (k, v.detach().numpy())
            for name, model in [("audio_encoder", net), ("audio_head", head)]
            for k, v in ((name + "." + sub, x) for sub, x in model.state_dict().items())
        ],
        c,
    )
    prep = AutoProcessor.from_pretrained(str(STORE), local_files_only=True)
    rng = np.random.default_rng(9355)
    w = [rng.normal(size=7321).astype("f") * 0.15 for _ in range(2)]
    raw = prep.feature_extractor(
        [resample(z) for z in w], sampling_rate=48000, padding=True, return_tensors="pt"
    )
    a = np.stack([prepared(z) for z in w])
    compare("input", a, raw["input_values"][:, 0], 1.0e-7)
    assert raw["padding_mask"].bool().all()
    x = mx.array(a[:, :, None])
    codec = m.codec(x)
    base = net.embedder(raw["input_values"])[0]
    compare("front", codec, base, 1.0e-4)
    compare("patch", m.patch(codec), net.patch_embedder(base)[0], 1.0e-4)
    ref = head(net(**raw).last_hidden_state).detach().numpy()
    out = m.run(a)[0]
    compare("network", out, ref, 2.0e-4)
    compare("separate", m.run(a[:1])[0], out[:1], 1.0e-4)


if __name__ == "__main__":
    torch.set_num_threads(2)
    test()
