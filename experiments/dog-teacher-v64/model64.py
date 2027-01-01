"""DOOM-SED. Fixed task lists, verified local assets and the upstream PyTorch reference."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from canine import read_ckpt
from prompts12 import HASH
from torch import nn

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
# We use the CLAP text tower specified by the released m3l code (unfused).
UPSTREAM = "d54862f9507a0700a82b43fca8cc561b2974f3aa"
ASSETS = {
    "best.ckpt": (
        "b-sigpro/doom-sed",
        "075500342be2b3b574c9150dfec5d14b44bd4f10",
        "checkpoints/best.ckpt",
        "5933b9c9697587d845ddc9750ecde7116402e7275e350f28c36ba2dfcd929d8e",
    ),
    "beats.pt": (
        "mooneyko/BEATs",
        "18cfdf9d43820b2db86c6dfde4ae2f7531d1f5ad",
        "BEATs_iter3_plus_AS2M.pt",
        "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34",
    ),
}
TASKS = (
    ("Dog",),
    (
        "Dog",
        "Cat",
        "Speech",
        "Dishes",
        "Blender",
        "Frying",
        "Running water",
        "Vacuum cleaner",
        "Alarm bell ringing",
        "Electric shaver toothbrush",
    ),
    (
        "Bark",
        "Yip",
        "Bow-wow",
        "Growling",
        "Whimper (dog)",
        "Howl",
        "Pant (dog)",
        "Dog",
        "Cat",
        "Speech",
    ),
)
WORDS = tuple(t for group in TASKS for t in group)


def fetch(folder):
    import requests

    root = folder / "doom64"
    root.mkdir(exist_ok=True, parents=True)
    for k, (repo, sha, name, h) in ASSETS.items():
        f = root / k
        if not f.is_file():
            t = f.with_suffix(".partial")
            with (
                requests.get(
                    f"https://huggingface.co/{repo}/resolve/{sha}/{name}",
                    stream=True,
                    timeout=(20, 180),
                ) as r,
                t.open("wb") as w,
            ):
                r.raise_for_status()
                for b in r.iter_content(1 << 20):
                    w.write(b)
            with t.open("rb") as s:
                if hashlib.file_digest(s, "sha256").hexdigest() != h:
                    raise ValueError(k)
            t.rename(f)
        with f.open("rb") as s:
            if hashlib.file_digest(s, "sha256").hexdigest() != h:
                raise ValueError(k)


@torch.inference_mode()
def prompts(folder):
    f = MODELS / "phrases64.pt"
    if not f.is_file():
        from transformers import (
            ClapTextConfig,
            ClapTextModelWithProjection,
            RobertaTokenizerFast,
        )

        cfg = ClapTextConfig.from_pretrained(folder / "clap", local_files_only=True)
        tokenizer = RobertaTokenizerFast.from_pretrained(
            folder / "clap", local_files_only=True
        )
        weights = read_ckpt(folder / "clap.bin", HASH)
        text = ClapTextModelWithProjection(cfg).eval()
        state = {
            k: v
            for k, v in weights.items()
            if k.startswith(("text_model.", "text_projection."))
        }
        for k, v in text.state_dict().items():
            if k.endswith(("token_type_ids", "position_ids")):
                state.setdefault(k, v)
        text.load_state_dict(state, strict=True, assign=True)

        def encode(g):
            labels = ["Sound of " + k.lower().replace("_", " ") for k in g]
            return text(
                **tokenizer(labels, padding=True, return_tensors="pt")
            ).text_embeds

        x = encode(WORDS)
        torch.testing.assert_close(
            x, torch.cat([encode(g) for g in TASKS]), rtol=5e-4, atol=1e-4
        )
        torch.save(dict(hash=HASH, words=WORDS, vectors=x.clone().contiguous()), f)
    d = torch.load(f, map_location="cpu", weights_only=True)
    if d["words"] != WORDS or d["hash"] != HASH:
        raise ValueError("queries")
    return d["vectors"]


def load(folder):
    def read(k):
        return read_ckpt(folder / "doom64" / k, ASSETS[k][-1])

    weights = read("best.ckpt")["state_dict"]
    return (
        {k[6:]: v for k, v in weights.items() if k.startswith("model.")},
        {k[13:]: v for k, v in weights.items() if k.startswith("preprocessor.")},
        read("beats.pt"),
    )


def frontend(x, pre):
    f = torch.as_tensor(x)
    window = pre["mel.spectrogram.window"]
    mag = torch.stft(f, 1024, hop_length=128, window=window, return_complex=True).abs()
    v = mag.transpose(1, 2) @ pre["mel.mel_scale.fb"]
    v = (20 * torch.log10(v.clamp_min(1e-5))).clamp(-50, 80)
    mu, sq = [
        pre["logmel_transforms.0.running_" + k].transpose(1, 2)
        for k in ("mean", "power")
    ]
    return ((v - mu) / (sq - mu**2).clamp_min(1e-6).sqrt()).clamp(-6.0, 6.0)


class Prompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(512, 768)

    def forward(self, x):
        return self.lin(x)


@torch.inference_mode()
def reference(wave, weights, pre, enc, queries):
    """Run upstream modules on CPU, for the numerical test only."""
    from m3l.audio.common.preprocessors import Clamp, Normalize, Preprocessor, Scale
    from m3l.audiotext.ov_sed.audio_backbone.cnn_beats_encoder import CNNBEATsEncoder
    from m3l.audiotext.ov_sed.models.ovsed import OpenVocabularySEDModel
    from m3l.third.beats.BEATs import BEATs, BEATsConfig

    m = Preprocessor(
        sample_rate=16000,
        n_fft=1024,
        hop_length=128,
        n_mels=128,
        wav_transforms=[Scale(normalize="none")],
        logmel_transforms=[Normalize(128), Clamp()],
    ).eval()
    m.load_state_dict(pre, strict=True, assign=True)
    f = m(wav=wave)
    torch.testing.assert_close(f["logx"], frontend(wave, pre), rtol=1e-4, atol=1e-4)
    beats = BEATs(BEATsConfig(enc["cfg"])).eval()
    beats.load_state_dict(enc["model"], strict=True)
    f["emb"] = beats.extract_features(f["wav"])[0]
    with torch.device("meta"):
        model = OpenVocabularySEDModel(
            768, 12, 3072, 11, 4, CNNBEATsEncoder(768), Prompt()
        )
    model.load_state_dict(weights, strict=True, assign=True)
    model = model.eval()
    audio = model.audio_encoder(f)
    outputs = []
    for task in queries.split([len(q) for q in TASKS]):
        scores, weak = model(
            f, task.expand(len(wave), -1, -1), return_logits=True, return_weak=True
        )
        outputs.append((scores, weak))
    return [
        t.cpu().numpy()
        for t in (
            f["emb"],
            audio,
            torch.cat([v[0] for v in outputs], -1),
            torch.cat([v[1] for v in outputs], -1),
        )
    ]


def signals():
    rng = np.random.default_rng(6401)
    x = rng.normal(0, 0.004, (2, 160000)).astype("f")
    x[0, 54000:65000] += 0.11 * np.sin(np.arange(11000) * 0.15)
    x[1, 81000:85000] += 0.03 * rng.normal(size=4000)
    x[1, 88000:] = 0.0
    return torch.from_numpy(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--reference", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.fetch:
        fetch(a.assets)
    q = prompts(a.assets)
    if a.reference:
        with torch.inference_mode():
            data = reference(signals(), *load(a.assets), q)
            print([(v.shape, float(v.std())) for v in data])
            np.savez("reference64.npz", *data)
