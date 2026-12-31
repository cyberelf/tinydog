"""Perch 2.0 transfer features on independent audio. No class lookup or audio metadata."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index, waves
from halfgrid import counts
from scipy.signal import resample_poly

REV = "f1171a27d83ee4a4871289daf3a846e46d6961d6"
URL = f"https://huggingface.co/matijama/perch-v2-pytorch/resolve/{REV}/encoder.safetensors"
SHA = "1c79a4af7cd9df9e4142d79d6cb2023ce723a71a5e462b00808ff8979e2c091e"
FILE = "perch15.safetensors"


def setup(path, device):
    from perchv2_pytorch import PerchV2
    from safetensors.torch import load_file

    src = path / FILE
    with src.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected weights")
    net = PerchV2(num_classes=None)
    net.load_state_dict(load_file(str(src)))
    net.encoder.to(device=device, memory_format=torch.channels_last)
    return net.eval()


def windows(w, n):
    # Three seconds of aligned output per five-second crop. Short sounds centered.
    u = resample_poly(w, 2, 1).astype("f")
    count = max(1, (n + 5) // 6) if len(u) > 160000 else 1
    for j in range(count):
        left = j * n // count
        right = (j + 1) * n // count
        t0 = round((left + right) * 8000) - 80000
        if count == 1:
            t0 = (len(u) - 160000) // 2
        lo = max(0, t0)
        hi = min(len(u), t0 + 160000)
        x = np.zeros(160000, dtype="f")
        x[lo - t0 : hi - t0] = u[lo:hi]
        centers = np.minimum(16000 * (np.arange(left, right) + 0.5), len(u) - 0.5) - t0
        loc = np.clip(centers / 10000 - 0.5, 0.0, 15.0)
        yield x, left, right, loc


@torch.inference_mode()
def compute(net, batch, device):
    y = net.frontend(torch.from_numpy(batch))
    z = net.encoder(y[:, None].contiguous(memory_format=torch.channels_last).to(device))
    return z.mean(3).transpose(1, 2).cpu().numpy()


def extract(p, model, device, batch=20):
    f = CACHE / p / "perch15.npy"
    if f.exists():
        return
    t = time.time()
    n = counts(index(p)["files"])
    bank = np.full((n.sum(), 1536), np.nan, dtype="f2")
    pending = []

    def flush():
        x = np.stack([r[0] for r in pending])
        z = compute(model, x, device)
        for v, (_, a, b, loc) in zip(z, pending, strict=True):
            u = loc.astype("i4")
            w = (loc - u)[:, None]
            bank[a:b] = (1.0 - w) * v[u] + w * v[np.minimum(u + 1, 15)]
        pending.clear()

    pos = 0
    for j, ((_, wave), k) in enumerate(zip(waves(p), n, strict=True)):
        if j % 400 == 0:
            print(p, j, len(n), time.strftime("%T"), flush=True)
        for x, a, b, loc in windows(wave, int(k)):
            pending.append((x, pos + a, pos + b, loc))
            if len(pending) >= batch:
                flush()
        pos += k
    if pending:
        flush()
    if not np.isfinite(bank).all() or pos != len(bank):
        raise ValueError("invalid embeddings")
    np.save(f, bank)
    print("Perch", p, bank.shape, round(time.time() - t, 1), flush=True)


@torch.inference_mode()
def verify(path, net, device):
    inp = next(waves("strong"))[1]
    x = next(windows(inp, max(2, len(inp) // 8000)))[0]
    batch = np.stack([x, np.zeros_like(x), x[::-1]])
    cpu = setup(path, "cpu")
    emb = cpu.embed(torch.from_numpy(batch))
    ref = emb[1].mean(2).numpy()
    z = compute(net, batch, device)
    diff = np.abs(z - ref)
    print("parity", ref.shape, float(diff.max()), float(diff.mean()), flush=True)
    if (
        not np.allclose(z.mean(1), emb[2].numpy(), atol=0.002, rtol=0.005)
        or diff.max() > 0.1
    ):
        raise RuntimeError("feature mismatch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--assets", default=Path("models"), type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    net = setup(a.assets, a.device)
    if a.verify:
        verify(a.assets, net, a.device)
    for p in a.parts:
        extract(p, net, a.device, a.batch)
