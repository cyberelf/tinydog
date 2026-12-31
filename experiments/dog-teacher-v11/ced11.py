"""Multi-scale acoustic evidence from a pinned CED-base safetensors checkpoint.

All paths use fixed audio only. Code and weights from the remote model card
are never dynamically imported. Auxiliary temporal scores use local pooling.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from audio4 import digest
from cache11 import BLOCK, CACHE, HOP, MOB_IDS, index
from safetensors.torch import load_file
from soundtags import vit
from specialist import subset
from tables11 import clip_features, context_features, layout
from torch.nn import functional as F
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

URL = "https://huggingface.co/mispeech/ced-base/resolve/db3e14a8db4c21b56b165261c39649741a900e7f/model.safetensors"
SHA = "314935693ed1dcef07576ca0c41277c51c642f3847bc5eb03918c5277eb79af9"
IDS = MOB_IDS + [
    1,
    2,
    3,
    5,
    6,
    9,
    10,
    11,
    12,
    13,
    15,
    16,
    20,
    21,
    22,
    25,
    27,
    42,
    44,
    47,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    65,
    69,
    70,
    71,
    86,
    101,
    104,
    113,
    116,
    134,
    137,
]


class CED:
    def __init__(self, folder, device):
        path = Path(folder) / "ced.safetensors"
        if digest(path) != SHA:
            raise ValueError("wrong CED asset")
        state = load_file(str(path))
        dt = torch.float16 if device == "mps" else torch.float32
        self.device = device
        self.dt = dt
        self.bn = tuple(
            state["encoder.init_bn." + p].float()
            for p in ("running_mean", "running_var", "weight", "bias")
        )
        self.w = {k: t.to(device, dt) for k, t in subset(state, "encoder.").items()}
        self.ln = [state["outputlayer.0." + k].float() for k in ("weight", "bias")]
        self.head = [
            state["outputlayer.1." + k][IDS].float() for k in ("weight", "bias")
        ]
        self.mel = MelSpectrogram(
            sample_rate=16000,
            win_length=512,
            n_fft=512,
            hop_length=160,
            n_mels=64,
            center=True,
        )
        self.db = AmplitudeToDB(top_db=120.0)

    @torch.inference_mode()
    def frames(self, wave):
        m = self.db(self.mel(torch.as_tensor(wave).float())[:, None])
        x = F.batch_norm(m.transpose(1, 2), *self.bn).transpose(1, 2).contiguous()
        w = self.w
        z = F.conv2d(
            x.to(self.device, self.dt),
            w["patch_embed.proj.weight"],
            w["patch_embed.proj.bias"],
            stride=16,
        )
        z = z + w["time_pos_embed"][..., : z.shape[-1]] + w["freq_pos_embed"]
        h = vit(z.flatten(2).transpose(1, 2), w)
        out = h.reshape(len(z), 4, z.shape[3], 768).float().cpu().mean(1)
        if not torch.isfinite(out).all():
            raise ValueError("nonfinite")
        return out

    @torch.inference_mode()
    def logits(self, x):
        return F.linear(F.layer_norm(x, (768,), *self.ln), *self.head).numpy()

    def crops(self, waves, size=80):
        scores = []
        for i in range(0, len(waves), size):
            h = self.frames(waves[i : i + size])
            scores.append(self.logits(h.mean(1)))
        return np.vstack(scores)

    def time_scores(self, x):
        # Use both local and full-context partitions of the same frozen tokens.
        h = self.frames(x)
        clip = self.logits(h.mean(1))
        t = (torch.arange(h.size(1)) + 0.5) * 0.16
        c = torch.arange(19)[:, None] * 0.5 + 0.5
        results = []
        for width in (0.27, 0.65):
            a = torch.exp(-0.5 * ((t - c) / width) ** 2)
            results.append(self.logits((a / a.sum(1, keepdim=True)) @ h))
        return np.stack(results + [np.tile(clip[:, None], (1, 19, 1))], axis=2)

    def local_scores(self, x):
        out = []
        for size in (16000, 40960):
            pad = (size - 16000) // 2
            w = F.pad(torch.as_tensor(x), (pad, pad)).unfold(-1, size, 8000)
            z = self.crops(w.reshape(-1, size), size=128 if size == 16000 else 64)
            out.append(z.reshape(len(x), 19, -1))
        return np.stack(out, axis=2)


def extract(net, part, which):
    base = CACHE / part
    spec = index(part)
    files = spec["files"]
    paths = {s: base / ("ced_" + s + ".npy") for s in which}
    todo = [s for s in which if not paths[s].exists()]
    if not todo:
        return
    x = np.fromfile(base / "pcm.bin", dtype="f").reshape(-1, BLOCK * HOP)
    assign = []
    first = 0
    for _, n, a, b in files:
        row = []
        while first < len(x) and spec["chunks"][first][0] < b:
            i, j, l, r = spec["chunks"][first]
            row.append((first, (i - a - l) * 640))
            first += 1
        offsets = np.array([p[1] for p in row])
        starts = np.arange(max(1, n // 8000 - 1)) * 8000
        dist = abs(starts[:, None] + 8000 - offsets - 80000)
        sel = np.argmin(dist, axis=1)
        indices = sel + row[0][0]
        hops = (starts - offsets[sel]) // 8000
        assert (
            (hops >= 0).all()
            and (hops < 19).all()
            and np.array_equal(hops * 8000 + offsets[sel], starts)
        )
        assign.append(np.column_stack([indices, hops]))
    a, b = np.vstack(assign).T
    for s in todo:
        t = time.time()
        fun = {"time": net.time_scores, "crops": net.local_scores}[s]
        step = 14 if s == "time" else 8
        z = np.concatenate([fun(x[i : i + step]) for i in range(0, len(x), step)])
        aligned = z[a, b]
        assert np.isfinite(aligned).all()
        np.save(paths[s], aligned.astype("f2"))
        print(
            part,
            "ced",
            s,
            aligned.shape,
            round(time.time() - t, 1),
            time.strftime("%T"),
            flush=True,
        )


def table(part, kinds=("time", "crops")):
    groups = layout(index(part)["files"])[0]
    views = [np.load(CACHE / part / ("ced_" + s + ".npy")).astype("f") for s in kinds]
    z = np.concatenate(views, axis=1)
    dogs = z[:, :, 2:9].max(2)
    cats = z[:, :, 9:14].max(2)
    dog = z[:, :, 2]
    bark = z[:, :, 3:7].max(2)
    animal = z[:, :, 1]
    cues = np.column_stack([dogs, cats, dog, bark, dogs - cats, animal])
    central = np.column_stack(
        [
            dogs.mean(1),
            cats.mean(1),
            dogs.min(1),
            cats.min(1),
            bark.mean(1),
            z[:, :, 16].mean(1),
        ]
    )
    return np.column_stack(
        [
            z.reshape(len(z), -1),
            cues,
            central,
            clip_features(central, groups),
            context_features(central, groups),
        ]
    ).astype("f")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sources", nargs="+", default=["time", "crops"])
    ap.add_argument("--assets", type=Path, default=Path("models"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = CED(args.assets, args.device)
    for p in args.parts:
        extract(model, p, args.sources)
