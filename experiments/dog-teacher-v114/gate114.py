"""Frozen PANNs Cnn14 DecisionLevelMax gate. No untrusted model code or pickled modules."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DOG = 74
GATE = 0.05
SHA = "dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142"


def load_weights(path):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("PANNs file does not match Zenodo record 3987831")
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def candidates(prob, n):
    """100 Hz detector output to padded sample ranges on the shared 16 kHz input."""
    active = np.asarray(prob) >= GATE
    if active.ndim != 1 or len(prob) != n // 160 + 1 or not np.isfinite(prob).all():
        raise ValueError("PANNs timeline")
    change = np.flatnonzero(np.diff(np.r_[False, active, False]))
    out = []
    for i, j in change.reshape(-1, 2):
        a, b = max(0, int(i) * 160 - 16000), min(n, int(j) * 160 + 16000)
        if out and a - out[-1][1] < 16000:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


class Gate:
    def __init__(self, path, device):
        self.device = device
        w = load_weights(path)
        self.mel = w["logmel_extractor.melW"].float()

        def norm(key):
            scale = w[key + ".weight"] / (w[key + ".running_var"] + 1e-5).sqrt()
            shift = w[key + ".bias"] - scale * w[key + ".running_mean"]
            return scale, shift

        self.scale, self.shift = norm("bn0")
        self.blocks = []
        for j in range(1, 7):
            pair = []
            for k in (1, 2):
                prefix = f"conv_block{j}."
                gain, bias = norm(prefix + "bn" + str(k))
                kernel = w[prefix + f"conv{k}.weight"] * gain[:, None, None, None]
                pair.append(
                    (
                        kernel.to(device, memory_format=torch.channels_last),
                        bias.to(device),
                    )
                )
            self.blocks.append(pair)
        self.fc = [w["fc1." + k].to(device) for k in ("weight", "bias")]
        self.dog = [
            w["fc_audioset." + k][DOG : DOG + 1].to(device) for k in ("weight", "bias")
        ]

    def features(self, x):
        power = (
            torch.stft(
                x,
                n_fft=1024,
                hop_length=320,
                window=torch.hann_window(1024),
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            .abs()
            .square()
        )
        db = 10 * (power.T @ self.mel).clamp_min(1e-10).log10()
        return db * self.scale + self.shift

    def score(self, features):
        x = features[None, None].to(self.device, memory_format=torch.channels_last)
        for j, block in enumerate(self.blocks):
            for kernel, bias in block:
                x = F.relu(F.conv2d(x, kernel, bias, padding=1))
            if j < 5:
                x = F.avg_pool2d(x, 2)
        y = x.mean(-1)
        z = F.avg_pool1d(y, 3, 1, 1) + F.max_pool1d(y, 3, 1, 1)
        z = F.relu(F.linear(z.transpose(1, 2), *self.fc))
        return F.linear(z, *self.dog).sigmoid().reshape(-1).cpu().numpy()

    @torch.inference_mode()
    def __call__(self, x):
        # 32 kHz input. Retain the exact floor sizing of each pooling layer.
        if x.dtype != np.float32 or x.ndim != 1 or len(x) < 513:
            raise ValueError("32 kHz mono expected")
        f = self.features(torch.from_numpy(x))
        n = len(f)
        if n < 32:
            raise ValueError("input shorter than the PANNs receptive grid")
        # Align tiles to the 32-frame output hop. Margins exceed the network
        # receptive field, so long tracks do not require an unbounded GPU buffer.
        q = n // 32
        blocks = []
        for start in range(0, q, 128):
            stop = min(q, start + 128)
            a = max(0, start - 10)
            b = min(q, stop + 10)
            scores = self.score(f[32 * a : (32 * b if b < q else n)])
            if len(scores) != b - a:
                raise ValueError("PANNs pooling")
            blocks.append(scores[start - a : stop - a])
        prob = np.concatenate(blocks).repeat(32)
        return np.pad(prob, (0, n - len(prob)), mode="edge")
