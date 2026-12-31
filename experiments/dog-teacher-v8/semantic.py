"""Inference adapter for the original Google YAMNet HDF5, on the V6 grid.

Model and class indices: github.com/tensorflow/models/tree/master/research/audioset/yamnet
Weights are fetched separately. The input spans 975 ms from each 500 ms start.
"""

import hashlib
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn

SHA = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"


def windowed(w):
    n = max(1, 1 + (len(w) - 16000) // 8000)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(w, (0, max(0, 16000 - len(w)))), 16000
    )[::8000][:n]


class Semantic:
    def __init__(self, weight, device="cpu"):
        if hashlib.sha256(Path(weight).read_bytes()).hexdigest() != SHA:
            raise ValueError("YAMNet weights do not match")
        self.device = device
        mel = lambda hz: np.log1p(hz / 700.0)
        centers = np.linspace(mel(125), mel(7500), 66)
        hz = np.linspace(0, 8000, 257)
        self.bank = torch.tensor(
            np.maximum(
                0,
                1
                - abs(mel(hz[:, None]) - centers[None, 1:-1])
                / (centers[1] - centers[0]),
            ),
            dtype=torch.float32,
        )
        self.hann = torch.hann_window(400)
        blocks = []
        with h5py.File(weight, "r") as f, torch.no_grad():

            def read(key, what):
                return torch.from_numpy(f[key + "/" + key + "/" + what + ":0"][:])

            for i in range(1, 15):
                for kind in (
                    ["conv"] if i == 1 else ["depthwise_conv", "pointwise_conv"]
                ):
                    key = "layer%d/%s" % (i, kind)
                    stride = (
                        2 if i in (1, 3, 5, 7, 13) and kind != "pointwise_conv" else 1
                    )
                    dw = kind == "depthwise_conv"
                    w = read(key, "depthwise_kernel" if dw else "kernel").permute(
                        (2, 3, 0, 1) if dw else (3, 2, 0, 1)
                    )
                    beta, m, v = [
                        read(key + "/bn", k)
                        for k in ["beta", "moving_mean", "moving_variance"]
                    ]
                    inv = (v + 1.0e-4).rsqrt()
                    cout, cin, k, _ = w.shape
                    if stride == 2:
                        blocks.append(nn.ZeroPad2d((0, 1, 0, 1)))
                    conv = nn.Conv2d(
                        cout if dw else cin,
                        cout,
                        k,
                        stride,
                        padding=int(stride == 1 and k == 3),
                        groups=cout if dw else 1,
                    )
                    conv.weight.copy_(w * inv[:, None, None, None])
                    conv.bias.copy_(beta - m * inv)
                    blocks.extend([conv, nn.ReLU()])
            self.w = read("logits", "kernel").to(device)
            self.b = read("logits", "bias").to(device)
        self.net = (
            nn.Sequential(*blocks)
            .eval()
            .to(device=device, memory_format=torch.channels_last)
        )

    @torch.inference_mode()
    def infer(self, windows):
        x = torch.from_numpy(np.array(windows, dtype="f", copy=True))
        stft = torch.fft.rfft(x.unfold(1, 400, 160)[:, :96] * self.hann, n=512)
        mel = (stft.abs() @ self.bank + 0.001).log()
        embedding = self.net(mel[:, None].to(self.device)).mean((2, 3))
        prob = (embedding @ self.w + self.b).sigmoid()
        return prob.cpu().numpy(), embedding.cpu().numpy()
