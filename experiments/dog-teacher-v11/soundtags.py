"""Independent fixed-length inference for additional PretrainedSED checkpoints."""

import json
from pathlib import Path

import torch
from audio4 import E
from backbone import NAMES
from canine import beats_pack, read_ckpt
from specialist import beats, beats_mel, subset
from torch.nn import functional as F
from torchaudio.compliance.kaldi import fbank

EXTRA = [
    "Caterwaul",
    "Cough",
    "Sneeze",
    "Sniff",
    "Snoring",
    "Snort",
    "Pant",
    "Whimper",
    "Squeal",
    "Crying, sobbing",
    "Whoop",
    "Canidae, wild dogs, wolves",
    "Wild animals",
    "Moo",
    "Tap",
    "Slap, smack",
    "Bell",
    "Chewing, mastication",
    "Baby laughter",
    "Whistle",
]
TAGS = NAMES + EXTRA
WEIGHTS = {
    "asbeats": (
        "BEATs_strong_1.pt",
        "db13a79ae90a0cfd0f9911a6a1d8cdb89324322bee642dcfe32de022123b8b54",
    ),
    "m2d": (
        "M2D_strong_1.pt",
        "5b467fe2980f90b7f6ee720440f8e87110f7a0cdf627376a32d80816b1a8e58a",
    ),
    "asit": (
        "ASIT_strong_1.pt",
        "7e5a9aee191260475e55e4fee71605945427d6bc6151312ffbad805f534b8590",
    ),
}


def vit(x, w):
    def ln(y, s):
        return F.layer_norm(y, (768,), w[s + ".weight"], w[s + ".bias"], 1.0e-6)

    def proj(y, s):
        return F.linear(y, w[s + ".weight"], w.get(s + ".bias"))

    n, t, h = x.shape
    for i in range(12):
        pre = f"blocks.{i}."
        y = proj(ln(x, pre + "norm1"), pre + "attn.qkv")
        q, k, v = y.reshape(n, t, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, h)
        x = x + proj(a, pre + "attn.proj")
        y = proj(ln(x, pre + "norm2"), pre + "mlp.fc1")
        x = x + proj(F.gelu(y), pre + "mlp.fc2")
    return ln(x, "norm")


class Tagger:
    def __init__(self, key, folder, device):
        fn, sha = WEIGHTS[key]
        self.key = key
        self.device = device
        self.dt = torch.float32 if device == "cpu" else torch.float16
        state = read_ckpt(Path(folder) / fn, sha)
        names = json.loads((E / "classes.json").read_text())
        cols = [names.index(k) for k in TAGS]
        assert len(names) == state["strong_head.bias"].numel()
        self.head = tuple(
            state["strong_head." + s][cols].float() for s in ("weight", "bias")
        )
        if key == "asbeats":
            self.w, self.bias = beats_pack(
                subset(state, "model.model."), device, self.dt
            )
        else:
            root = "model.backbone." if key == "m2d" else "model."
            w = subset(state, root)
            if key == "m2d":
                self.spec = subset(state, "model.to_spec.")
                self.stats = w["norm_stats"].float().tolist()
            else:
                pos = w["pos_embed"].float()
                patches = pos[:, 1:].transpose(1, 2).reshape(1, 768, 8, 37)
                vec = F.interpolate(
                    patches, size=(62, 8), mode="bicubic", align_corners=False
                )
                w["pos_embed"] = torch.cat(
                    [pos[:, :1], vec.flatten(2).transpose(1, 2)], dim=1
                )
            self.w = {k: z.to(device, self.dt) for k, z in w.items()}

    def m2d_mel(self, w):
        # Use the exact trained filterbank and Fourier kernels in the checkpoint.
        y = F.pad(w[:, None], (200, 200), mode="reflect")
        a = F.conv1d(y, self.spec["stft.wcos"], stride=160)
        b = F.conv1d(y, self.spec["stft.wsin"], stride=160)
        m = self.spec["mel_basis"] @ (a.square() + b.square())
        return (
            ((m + torch.finfo(torch.float32).eps).log() - self.stats[0]) / self.stats[1]
        ).unsqueeze(1)

    @staticmethod
    def asit_mel(w):
        m = torch.stack(
            [
                fbank(
                    (v - v.mean())[None, :],
                    htk_compat=True,
                    sample_frequency=16000,
                    use_energy=False,
                    window_type="hanning",
                    num_mel_bins=128,
                    dither=0.0,
                    frame_shift=10,
                )
                for v in w
            ]
        )
        return ((m + 4.2677393) / (2 * 4.5689974))[:, None]

    def encode(self, wave):
        if self.key == "asbeats":
            return beats(beats_mel(wave).to(self.device, self.dt), self.w, self.bias)
        x = torch.as_tensor(wave)
        m = self.m2d_mel(x) if self.key == "m2d" else self.asit_mel(x)
        w = self.w
        y = F.conv2d(
            m.to(self.device, self.dt),
            w["patch_embed.proj.weight"],
            w["patch_embed.proj.bias"],
            stride=16,
        )
        tokens = y.flatten(2).transpose(1, 2)
        assert tokens.shape[1] + 1 == w["pos_embed"].shape[1]
        h = vit(
            torch.cat([w["cls_token"].expand(len(y), -1, -1), tokens], 1)
            + w["pos_embed"],
            w,
        )
        if self.key == "m2d":
            h = (
                h[:, 1:]
                .reshape(len(y), 5, 62, 768)
                .transpose(1, 2)
                .reshape(len(y), 62, 3840)
            )
        return h

    @torch.inference_mode()
    def __call__(self, wave):
        y = self.encode(wave).float().cpu().transpose(1, 2)
        y = (
            F.adaptive_avg_pool1d(y, 250)
            if y.size(-1) > 250
            else F.interpolate(y, size=250, mode="linear", align_corners=False)
        )
        return F.linear(y.transpose(1, 2), *self.head).numpy()


def extract(keys, parts, folder, device):
    import time

    import numpy as np
    from cache11 import BLOCK, CACHE, HOP, index

    torch.set_num_threads(2)
    models = {k: Tagger(k, folder, device) for k in keys}
    if "m2d" in models:
        print("m2d normalization", models["m2d"].stats, flush=True)
    for part in parts:
        base = CACHE / part
        needed = [k for k in keys if not (base / (k + ".bin")).exists()]
        if not needed:
            continue
        m = index(part)
        x = np.fromfile(base / "pcm.bin", dtype="f").reshape(-1, HOP * BLOCK)
        assert len(x) == len(m["chunks"])
        for k in needed:
            t = time.time()
            rows = np.empty((m["files"][-1][-1], len(TAGS)), dtype="f2")
            step = 7 if k == "asbeats" else 14
            for i in range(0, len(x), step):
                z = models[k](x[i : i + step])
                for v, (a, b, l, r) in zip(z, m["chunks"][i : i + step], strict=True):
                    rows[a:b] = v[l:r]
            assert np.isfinite(rows).all()
            tmp = base / (k + ".partial")
            rows.tofile(tmp)
            tmp.replace(base / (k + ".bin"))
            print(
                k,
                part,
                len(x),
                round(time.time() - t, 1),
                time.strftime("%T"),
                flush=True,
            )
        del x


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+")
    parser.add_argument(
        "--sources", nargs="+", choices=WEIGHTS, default=["m2d", "asit", "asbeats"]
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--assets", type=Path, default=Path("models"))
    opt = parser.parse_args()
    extract(opt.sources, opt.parts, opt.assets, opt.device)
