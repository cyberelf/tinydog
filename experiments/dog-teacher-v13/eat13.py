"""Read the Scicom EAT-Large audio tagger using local ops and verified safetensors.
The class token is the trained clip output. Per-patch projections are experimental.
Reference https://huggingface.co/Scicom-intl/Melati-AudioSet-EAT-Large
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from audio4 import digest
from cache11 import CACHE, index
from safetensors.torch import load_file
from specialist import dense, subset
from torch.nn import functional as F
from torchaudio.compliance.kaldi import fbank

REPO = "Scicom-intl/Melati-AudioSet-EAT-Large"
REV = "82762af3cdcfae80bbc964074184c0ffe962f90b"
SHA = "7dd9b4089a84729b353bd6562e1982c3d7ee5cc6c758d7fb419d26dda9c2801e"
COLUMNS = [
    *range(72, 88),
    0,
    3,
    5,
    7,
    9,
    12,
    14,
    17,
    19,
    22,
    24,
    25,
    32,
    36,
    38,
    *range(40, 51),
    55,
    60,
    61,
    62,
    64,
    66,
    67,
    69,
    91,
    96,
    104,
    114,
    121,
    122,
    124,
    132,
    134,
    137,
]


def spec(wave):
    x = torch.as_tensor(wave).float()
    x = x - x.mean(1, keepdim=True)
    m = torch.stack(
        [
            fbank(
                w[None],
                num_mel_bins=128,
                htk_compat=True,
                sample_frequency=16000,
                frame_shift=10,
                window_type="hanning",
                use_energy=False,
                dither=0.0,
            )
            for w in x
        ]
    )
    m = F.pad(m, (0, 0, 0, max(0, 1024 - m.shape[1])))[:, :1024]
    return (m.unsqueeze(1) + 4.268) / 9.138


class Eat:
    def __init__(self, folder, device):
        path = Path(folder) / "eat_large.safetensors"
        if digest(path) != SHA:
            raise ValueError("invalid model checksum")
        state = subset(load_file(str(path)), "model.")
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.device = device
        self.w = {
            k: v.to(device, self.dtype)
            for k, v in state.items()
            if not k.startswith(("fc_norm", "head"))
        }
        self.output = {
            k: v.float() for k, v in state.items() if k.startswith(("fc_norm", "head"))
        }
        self.w["fixed_positional_encoder.positions"] = self.w[
            "fixed_positional_encoder.positions"
        ][:, :512]

    def project(self, x):
        z = self.output
        t = F.layer_norm(x, (1024,), z["fc_norm.weight"], z["fc_norm.bias"], 1.0e-5)
        return dense(t, z, "head")

    @torch.inference_mode()
    def __call__(self, wave):
        w = self.w

        def layer(a, k):
            return F.layer_norm(a, (1024,), w[k + ".weight"], w[k + ".bias"], 1.0e-6)

        n = len(wave)
        v = spec(wave).to(self.device, self.dtype)
        x = (
            F.conv2d(
                v,
                w["local_encoder.proj.weight"],
                w["local_encoder.proj.bias"],
                stride=16,
            )
            .flatten(2)
            .transpose(1, 2)
        )
        x = x + w["fixed_positional_encoder.positions"]
        x = layer(torch.cat([w["extra_tokens"].expand(n, -1, -1), x], 1), "pre_norm")
        for i in range(24):
            k = f"blocks.{i}."
            qv = dense(x, w, k + "attn.qkv").reshape(n, 513, 3, 16, 64)
            q, a, b = qv.permute(2, 0, 3, 1, 4).unbind()
            z = (
                F.scaled_dot_product_attention(q, a, b)
                .transpose(1, 2)
                .reshape(n, 513, 1024)
            )
            x = layer(x + dense(z, w, k + "attn.proj"), k + "norm1")
            h = dense(F.gelu(dense(x, w, k + "mlp.fc1")), w, k + "mlp.fc2")
            x = layer(x + h, k + "norm2")
        cls = x[:, 0].float().cpu()
        tags = self.project(cls)
        frames = x[:, 1:].float().reshape(n, 64, 8, 1024).mean(2).cpu()
        local = self.project(frames)[:, :, COLUMNS]
        t = (torch.arange(250) + 0.5) * 0.25 - 0.5
        left = t.floor().long()
        f = (t - left)[None, :, None]
        timed = (
            local[:, left.clamp(0, 63)] * (1 - f)
            + local[:, (left + 1).clamp(0, 63)] * f
        )
        return torch.cat([cls, tags], 1).numpy(), timed.numpy()


def extract(p, net, bs):
    base = CACHE / p
    meta = index(p)
    files, blocks = meta["files"], meta["chunks"]
    out = base / "eat13.bin"
    cls = base / "eat13.npy"
    if out.exists() and cls.exists():
        if out.stat().st_size != files[-1][3] * len(COLUMNS) * 2:
            raise ValueError("wrong cache size")
        return
    data = np.memmap(base / "pcm.bin", dtype="f", mode="c", shape=(len(blocks), 160000))
    temp = out.with_suffix(".partial")
    start = time.time()
    heads = []
    with temp.open("wb") as f:
        for i in range(0, len(data), bs):
            x, y = net(data[i : i + bs])
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("nonfinite")
            heads.append(x)
            for j, (a, b, l, r) in enumerate(blocks[i : i + bs]):
                assert b - a == r - l
                y[j, l:r].astype("f2").tofile(f)
            if i % (bs * 40) == 0:
                print(p, i, len(blocks), time.strftime("%T"), flush=True)
    temp.replace(out)
    np.save(cls, np.concatenate(heads, 0))
    print(
        "eat13",
        p,
        len(files),
        round(time.time() - start, 2),
        time.strftime("%T"),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(2)
    net = Eat(a.assets, a.device)
    for p in a.parts:
        extract(p, net, a.batch)
