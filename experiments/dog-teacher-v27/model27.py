"""Tensor implementation of the pinned YFCC100M separator's forward computation.
Use 40-sample blocks at a 20-sample hop. Always crop to the original signal length.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from assets27 import MODELS, RES
from learning import save
from torch.nn import functional as F


class Separator:
    def __init__(self, device="cpu", path=MODELS / "mix27.npz"):
        self.device = device
        with np.load(path) as f:
            self.params = {k: torch.as_tensor(f[k], device=device) for k in f}
        if len(self.params) != 390 or any(
            a.dtype != torch.float32 for a in self.params.values()
        ):
            raise ValueError("MixIT parameter layout")

    def normalize(self, x, base):
        w = self.params
        x = F.relu(x) - w[base + "/prelu/prelu"] * F.relu(-x)
        mu = x.mean(1, keepdim=True)
        var = (x - mu).square().mean(1, keepdim=True)
        a = (var + 0.001).rsqrt() * w[base + "/instance_norm/gamma"]
        return x * a + (w[base + "/instance_norm/beta"] - mu * a)

    def block(self, x, j):
        w = self.params
        stem = f"improved_tdcn/conv_block_{j}/tdcn_block/"

        def project(z, label):
            p = stem + label + "/"
            return (z @ w[p + "dense/kernel"]) * w[p + "dense_scale/scale_layer"]

        a = self.normalize(project(x, "dense1"), stem + "normact1")
        k = stem + "timeconv/separable_conv/"
        kernel = w[k + "depthwise_kernel"][:, 0, :, 0]
        d = 2 ** (j % 8)
        q = F.pad(a, (0, 0, d, d))
        length = a.shape[1]
        z = (
            q[:, :length] * kernel[0]
            + a * kernel[1]
            + q[:, 2 * d :] * kernel[2]
            + w[k + "bias"]
        )
        return x + project(self.normalize(z, stem + "normact2"), "dense2")

    @torch.no_grad()
    def infer(self, x):
        if x.ndim != 2:
            raise ValueError("batch of mono waveforms")
        w = self.params
        n = x.shape[1]
        y = F.pad(x, (0, max(40 - n, (-n) % 20))).unfold(1, 40, 20)
        enc = F.relu(y @ w["conv_encoder/dense/kernel"])
        u = (enc @ w["initial_dense/dense/kernel"] + w["initial_dense/dense/bias"]) * w[
            "initial_dense/dense_scale/scale_layer"
        ]
        for j in range(32):
            u = self.block(u, j)
        mask = (u @ w["dense/kernel"]).reshape(*u.shape[:2], 8, 256).sigmoid()
        data = mask * enc[:, :, None, :]
        f = (
            (data.reshape(-1, 256) @ w["conv_decoder/dense_1/kernel"])
            .reshape(*data.shape[:3], 40)
            .transpose(1, 2)
        )
        out = F.pad(f[:, :, :, :20], (0, 0, 0, 1)) + F.pad(
            f[:, :, :, 20:], (0, 0, 1, 0)
        )
        y = out.flatten(2)[:, :, :n]
        return y + (x[:, None] - y.sum(1, keepdim=True)) / 8


def test(device, ref):
    net = Separator(device, ref / "weights.npz")
    tests = []
    for n in [16000, 35563, 160000]:
        with np.load(ref / ("ref" + str(n) + ".npz")) as f:
            x = torch.tensor(f["x"][:, 0], device=device)
            expected = f["y"]
        start = time.perf_counter()
        y = net.infer(x).cpu().numpy()
        elapsed = time.perf_counter() - start
        err = y - expected
        stats = {
            "samples": n,
            "relative": float(np.linalg.norm(err) / np.linalg.norm(expected)),
            "largest": float(abs(err).max()),
            "mix": float(abs(y.sum(1) - x.cpu().numpy()).max()),
        }
        tests.append(stats)
        print(device, n, round(elapsed, 3), stats, flush=True)
    if any(
        r["relative"] > 0.001 or r["mix"] > 1e-5 or not np.isfinite(r["relative"])
        for r in tests
    ):
        raise AssertionError("reference discrepancy")
    save(tests, RES / ("verify27_" + device + ".json"))
    if device == "cpu":
        import shutil

        MODELS.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ref / "weights.npz", MODELS / "mix27.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reference", type=Path, default=Path("reference27"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    test(args.device, args.reference)
