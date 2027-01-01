"""Run the packaged Transformers implementation offline on synthetic sounds only."""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from asset93 import MODELS, RES, STORE, WEIGHTS, check
from audio93 import prepared, resample
from prompts93 import PROMPTS
from transformers import AutoProcessor, PeAudioFrameLevelModel

LOCAL = Path("local93")
TAPS = (7, 14, 21, 28)


def signals():
    rng = np.random.default_rng(9304)
    out = []
    for i, length in enumerate((6387, 18093, 76133, 160000)):
        t = np.arange(length) / 16000
        width = 0.045 * (i + 1)
        v = (
            0.23
            * np.sin(2 * np.pi * (180 + 110 * t) * t)
            * np.exp(-(((t - 0.37 * (t[-1])) / width) ** 2))
        )
        v += rng.normal(size=len(t)) * (0.0025 + 0.07 * (np.mod(t, 0.71) < 0.095))
        if i == 3:
            v[96000:124000] = 0.0
        out.append(v.astype("f"))
    return out


@torch.inference_mode()
def run():
    t = time.time()
    check()
    LOCAL.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    pre = AutoProcessor.from_pretrained(str(STORE), local_files_only=True)
    model, info = PeAudioFrameLevelModel.from_pretrained(
        str(STORE),
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError((key, str(info[key])[:512]))
    model.eval()

    def text(prompts):
        tokens = pre.tokenizer(list(prompts), padding=True, return_tensors="pt")
        kwargs = {k: tokens[k] for k in ("input_ids", "attention_mask")}
        ref = model.text_model(**kwargs, output_hidden_states=True)
        return kwargs, model.text_audio_head(ref.hidden_states[-1][:, 0]).numpy()

    pool = []
    for s in range(0, len(PROMPTS), 12):
        pool.append(text(PROMPTS[s : s + 12])[1])
    d = np.vstack(pool)
    if len(d) != len(PROMPTS) or not np.isfinite(d).all():
        raise ValueError("queries")
    a, b = model.text_audio_logit_scale.item(), model.text_audio_logit_bias.item()
    tokens, e = text(PROMPTS[:4])
    if not np.allclose(e, d[: len(e)], rtol=0.002, atol=0.0001):
        raise ValueError("query batching")
    print("text", d.shape, a, b, round(time.time() - t, 2), flush=True)
    saved = {}

    def grab(k):
        def take(module, inputs, output):
            saved[k] = output[0, 1:].detach().cpu().numpy().copy()

        return take

    handles = [
        model.audio_encoder.layers[k - 1].register_forward_hook(grab(k)) for k in TAPS
    ]
    refs = []
    for i, x in enumerate(signals()):
        wav = pre.feature_extractor(
            [resample(x)], sampling_rate=48000, padding=True, return_tensors="pt"
        )
        if (
            not np.array_equal(prepared(x), wav["input_values"][0, 0].numpy())
            or not wav["padding_mask"].bool().all()
        ):
            raise ValueError("waveform")
        net = model(**tokens, **wav, output_hidden_states=True)
        y = net.audio_embeds[0].numpy()
        l = y @ d.T * a + b
        err = float(abs(net.logits_audio_text[0].numpy().T - l[:, : len(e)]).max())
        print(i, len(x), y.shape, l.shape, err, round(time.time() - t, 2), flush=True)
        if err > 0.002 or not np.isfinite(l).all():
            raise ValueError("text/audio score")
        if set(saved) != set(TAPS):
            raise ValueError("tap metadata")
        save = {f"layer{k}": saved[k] for k in TAPS}
        np.savez(LOCAL / f"ref{i}.npz", pcm=x, output=y, logits=l, **save)
        refs.append(dict(length=len(x), frames=len(y), direct_max=err))
        del net, save
        saved.clear()
        gc.collect()
    for h in handles:
        h.remove()
    np.savez(
        MODELS / "text93.npz",
        queries=PROMPTS,
        vector=d,
        scale=a,
        bias=b,
        source=WEIGHTS[-1],
    )
    RES.mkdir(exist_ok=True)
    (RES / "ref93.json").write_text(
        json.dumps(dict(queries=len(d), signals=refs), indent=2) + "\n"
    )


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(2)
    run()
