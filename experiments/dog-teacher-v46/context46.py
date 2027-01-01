"""Ten-second interventions. Keep the target second in place, or remove it."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from backbone import Encoder, spectrum
from cache11 import CACHE
from clock32 import mapping
from learning import save

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RES = ROOT / "results"
N = 160000
SR = 16000
DIM = 25 * 20 + 4 * 20


class Torch:
    def __init__(self, device):
        self.net = Encoder("atst", device)

    @torch.inference_mode()
    def logits(self, x):
        from backbone import tokens, transformer

        spec = spectrum(x, "atst").to(self.net.device, self.net.dtype)
        t = tokens(spec, "atst", self.net.w)
        return transformer(t, self.net.w, "atst")[:, :, 768:].float().cpu().numpy()


class Metal:
    def __init__(self, low=True):
        import mlx.core as mx

        mx.set_cache_limit(460 * 1024**2)
        self.dtype = mx.float16 if low else mx.float32
        self.w = {
            k: mx.array(v.numpy()).astype(self.dtype)
            for k, v in Encoder("atst", "cpu").w.items()
        }
        mx.eval(self.w)

    def logits(self, x):
        import mlx.core as mx
        from mlx.nn import gelu

        w = self.w
        b = len(x)
        spec = spectrum(x, "atst")
        a = mx.array(spec[:, 0, :, :1000].contiguous().numpy()).astype(self.dtype)
        a = a.reshape(b, 64, 250, 4).transpose(0, 2, 1, 3).reshape(b, 250, 256)

        def norm(u, key):
            return mx.fast.layer_norm(u, w[key + ".weight"], w[key + ".bias"], 1e-6)

        def linear(u, key):
            y = u @ w[key + ".weight"].T
            return y + w[key + ".bias"] if key + ".bias" in w else y

        a = linear(a, "patch_embed.patch_embed") + w["pos_embed"][:, 1:]
        for i in range(12):
            p = f"blocks.{i}."
            h = linear(norm(a, p + "norm1"), p + "attn.qkv").reshape(b, 250, 3, 12, 64)
            q, k, v = [h[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
            z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            a = a + linear(
                z.transpose(0, 2, 1, 3).reshape(b, 250, 768), p + "attn.proj"
            )
            u = linear(norm(a, p + "norm2"), p + "mlp.fc1")
            a = a + linear(gelu(u), p + "mlp.fc2")
        res = linear(norm(a, "norm_frame"), "strong_head").astype(mx.float32)
        mx.eval(res)
        return np.asarray(res)


def masks():
    edge = 160
    ramp = np.sin(np.linspace(0, np.pi / 2, edge, dtype="f")) ** 2
    m = np.zeros((19, N), "f")
    for j in range(19):
        k = j * 8000
        m[j, k : k + SR] = 1
        if k != 0:
            m[j, k : k + edge] = ramp
        if j != 18:
            m[j, k + SR - edge : k + SR] = ramp[::-1]
    return m


def compact(x, j):
    t = np.arange(250)[None, :]
    left = (25 * j) // 2
    inner = x[np.arange(len(j))[:, None], left[:, None] + np.arange(25)]
    outside = (t < left[:, None]) | (t >= left[:, None] + 25)
    peak = np.where(outside[:, :, None], x, -np.inf).max(1)
    avg = (x * outside[:, :, None]).sum(1) / 225
    v = np.column_stack([inner.reshape(-1, 500), peak, avg, x.max(1), x.mean(1)])
    if v.shape != (len(j), DIM) or not np.isfinite(v).all():
        raise ValueError("invalid features")
    return v.astype("f2")


def proof(devices):
    rng = np.random.default_rng(4601)
    s = np.array([0, 5, 18])
    raw = rng.normal(0, 0.04, (len(s), N)).astype("f")
    m = masks()[s]
    solo = raw * m
    other = raw * (1 - m)
    assert np.max(abs(raw - solo - other)) < 1.0e-7
    for i, j in enumerate(s):
        k = j * 8000
        assert not solo[i, :k].any() and not solo[i, k + SR :].any()
        assert not other[i, k + 160 : k + SR - 160].any()
    x = np.concatenate([raw, solo, other])
    ref = Torch("cpu").logits(x)
    assert compact(ref, np.tile(s, 3)).shape == (9, DIM)
    checks = {}
    for d in devices:
        y = model(d).logits(x)
        err = float(np.linalg.norm(ref - y) / np.linalg.norm(ref))
        checks[d] = {"relative": err, "absolute_max": float(np.max(np.abs(ref - y)))}
        print(d, checks[d], flush=True)
        if err > (0.0002 if d == "mlx" else 0.012):
            raise ValueError("parity")
    save(checks, RES / "parity46.json")


def model(d):
    if d in ("mlx", "half"):
        return Metal(d == "half")
    return Torch(d)


def process(net, p, modes, batch):
    obj = mapping(p)
    row, offset = np.nonzero(obj.owner[:, ::2])
    assert len(row) == obj.n
    base = CACHE / p
    waves = np.memmap(base / "pcm.bin", dtype="f", mode="r").reshape(-1, N)
    assert len(waves) == len(obj.owner)
    m = masks()
    for mode in modes:
        path = base / f"context46_{mode}.npy"
        if path.exists():
            assert np.load(path, mmap_mode="r").shape == (len(row), DIM)
            continue
        tmp = path.with_suffix(".pending")
        out = np.lib.format.open_memmap(
            tmp, dtype="f2", mode="w+", shape=(len(row), DIM)
        )
        ref = mode == "reference"
        size = len(waves) if ref else len(row)
        start = time.monotonic()
        for lo in range(0, size, batch):
            hi = min(lo + batch, size)
            if ref:
                a, b = np.searchsorted(row, [lo, hi])
                y = net.logits(waves[lo:hi].copy())
                out[a:b] = compact(y[row[a:b] - lo], offset[a:b])
            else:
                sl = slice(lo, hi)
                mask = m[offset[sl]]
                x = waves[row[sl]] * (mask if mode == "solo" else 1 - mask)
                out[sl] = compact(net.logits(x), offset[sl])
            if hi == size or hi % (batch * 80) == 0:
                print(
                    p,
                    mode,
                    hi,
                    size,
                    round(time.monotonic() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
        out.flush()
        del out
        tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--check", nargs="+", choices=["mps", "half", "mlx"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "mlx", "half"])
    ap.add_argument("--batch", default=12, type=int)
    ap.add_argument(
        "--modes",
        nargs="+",
        choices=["reference", "solo", "rest"],
        default=["reference", "solo", "rest"],
    )
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.check:
        proof(args.check)
    if args.parts:
        net = model(args.device)
        for p in args.parts:
            process(net, p, args.modes, args.batch)
