"""Single-recording Apple GPU path. All packet boundaries match the TensorFlow model."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from assets27 import MODELS, RES
from learning import save


@mx.compile
def normact(x, pre, gamma, beta):
    y = mx.maximum(x, 0.0) + pre * mx.minimum(x, 0.0)
    m = mx.mean(y, axis=0, keepdims=True)
    var = mx.mean((y - m) ** 2, axis=0, keepdims=True)
    return (y - m) * mx.rsqrt(0.001 + var) * gamma + beta


@mx.compile
def depth(left, x, right, a, b, c, d):
    return left * a + x * b + right * c + d


class Metal:
    def __init__(self, path=MODELS / "mix27.npz"):
        mx.set_cache_limit(460 * 1024**2)
        with np.load(path) as f:
            w = {k: mx.array(f[k]) for k in f}
        self.w = w
        self.blocks = []
        for j in range(32):
            stem = f"improved_tdcn/conv_block_{j}/tdcn_block/"

            def params(d, stem=stem):
                a = stem + f"normact{d}/"
                b = stem + f"dense{d}/"
                return (
                    w[b + "dense/kernel"],
                    w[b + "dense_scale/scale_layer"],
                    w[a + "prelu/prelu"],
                    w[a + "instance_norm/gamma"],
                    w[a + "instance_norm/beta"],
                )

            k = stem + "timeconv/separable_conv/"
            self.blocks.append(
                (
                    params(1),
                    params(2),
                    w[k + "depthwise_kernel"][:, 0, :, 0],
                    w[k + "bias"],
                )
            )
        mx.eval(w, self.blocks)

    def infer(self, x):
        if x.ndim != 1:
            raise ValueError("one waveform at a time")
        n = len(x)
        w = self.w
        x = mx.array(np.asarray(x, dtype="f"))
        a = mx.pad(x, [(0, max(40 - n, (-n) % 20))]).reshape(-1, 20)
        frames = mx.concatenate([a[:-1], a[1:]], axis=1)
        e = mx.maximum(0.0, frames @ w["conv_encoder/dense/kernel"])
        u = (e @ w["initial_dense/dense/kernel"] + w["initial_dense/dense/bias"]) * w[
            "initial_dense/dense_scale/scale_layer"
        ]
        for j, (one, two, k, b) in enumerate(self.blocks):
            h = normact((u @ one[0]) * one[1], *one[2:])
            d = 2 ** (j % 8)
            t = mx.pad(h, [(d, d), (0, 0)])
            mid = depth(t[: h.shape[0]], h, t[2 * d :], k[0], k[1], k[2], b)
            v = normact(mid, *two[2:])
            u = u + (v @ two[0]) * two[1]
        m = mx.sigmoid((u @ w["dense/kernel"]).reshape(-1, 8, 256))
        r = (
            (m * e[:, None, :]).reshape(-1, 256) @ w["conv_decoder/dense_1/kernel"]
        ).reshape(-1, 8, 40)
        left, right = mx.split(r, 2, axis=-1)
        est = mx.pad(left, [(0, 1), (0, 0), (0, 0)]) + mx.pad(
            right, [(1, 0), (0, 0), (0, 0)]
        )
        sep = est.transpose(1, 0, 2).reshape(8, -1)[:, :n]
        y = sep + (x[None, :] - mx.sum(sep, axis=0, keepdims=True)) * 0.125
        mx.eval(y)
        return np.array(y)


def check(path):
    model = Metal()
    checks = []
    for n in [16000, 35563, 160000, 160000, 160000]:
        r = np.load(path / ("ref" + str(n) + ".npz"))
        x = r["x"][0, 0]
        ref = r["y"][0]
        t = time.perf_counter()
        y = model.infer(x)
        dt = time.perf_counter() - t
        err = np.linalg.norm(y - ref) / np.linalg.norm(ref)
        mix = abs(y.sum(0) - x).max()
        print(n, round(dt, 3), float(err), float(mix), flush=True)
        if not (mix < 1.0e-5 and err < 0.001):
            raise ValueError("reference disagreement")
        if len(checks) < 3:
            checks.append(
                {
                    "samples": n,
                    "relative": float(err),
                    "mix": float(mix),
                    "largest": float(abs(y - ref).max()),
                }
            )
    save(checks, RES / "verify27_mlx.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=Path("reference27"))
    check(ap.parse_args().reference)
