"""Cache the household ATST after block nine and the parallel local CNN before fusion."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from backbone import spectrum, tokens, transformer
from cache11 import CACHE, index
from specialist import Specialist, cnn_input
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
DEPTH = 9
N = 250
TICKS = 156
D = 768
C = 128
SIZE = N * D + TICKS * C


def states(x, w):
    def ln(a, k):
        return F.layer_norm(a, (768,), w[k + ".weight"], w[k + ".bias"], 1e-6)

    def fc(a, k):
        return F.linear(a, w[k + ".weight"], w.get(k + ".bias"))

    b, t, _ = x.shape
    for i in range(12):
        p = f"blocks.{i}."
        u = fc(ln(x, p + "norm1"), p + "attn.qkv").reshape(b, t, 3, 12, 64)
        q, k, v = u.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, 768)
        x = x + fc(z, p + "attn.proj")
        x = x + fc(F.gelu(fc(ln(x, p + "norm2"), p + "mlp.fc1")), p + "mlp.fc2")
        yield x


def features(model, x):
    mel = spectrum(x, "atst").to(model.device, model.dt)
    return tokens(mel, "atst", model.enc)


@torch.inference_mode()
def encode(model, x):
    c = model.conv(cnn_input(x).to(model.device, model.dt))
    mel = features(model, x)
    for i, v in enumerate(states(mel, model.enc), 1):
        if i == DEPTH:
            if v.shape[1:] != (N, D) or c.shape[1:] != (TICKS, C):
                raise ValueError((v.shape, c.shape))
            return torch.cat([v.flatten(1), c.flatten(1)], 1).cpu().numpy()
    raise ValueError("depth")


@torch.inference_mode()
def check(model):
    torch.manual_seed(4801)
    wave = torch.randn(2, 160000) * 0.06
    wave[:, 91000:] = 0.0
    mel = features(model, wave)
    v = transformer(mel, model.enc, "atst")[:, :, :768]
    layers = list(states(mel, model.enc))
    last = F.layer_norm(
        layers[-1],
        (D,),
        model.enc["norm_frame.weight"],
        model.enc["norm_frame.bias"],
        1e-6,
    )
    err = float((last - v).abs().max())
    h = encode(model, wave)
    if (
        not np.array_equal(h[:, : N * D], layers[DEPTH - 1].flatten(1).cpu().numpy())
        or err > 1e-4
    ):
        raise ValueError(("tap", err))
    print("reference check", err, h.shape, flush=True)


def read(p):
    return np.memmap(
        CACHE / p / "act48.bin",
        mode="r",
        dtype="f2",
        shape=(len(index(p)["chunks"]), SIZE),
    )


def write(p, model, batch):
    n = len(index(p)["chunks"])
    root = CACHE / p
    final = root / "act48.bin"
    size = SIZE * 2
    if final.exists():
        if final.stat().st_size != n * size:
            raise ValueError("file size")
        return
    wav = np.memmap(root / "pcm.bin", mode="c", dtype="f").reshape(-1, 160000)
    if len(wav) != n:
        raise ValueError("pcm length")
    tmp = final.with_suffix(".part")
    begin = tmp.stat().st_size // size if tmp.is_file() else 0
    start = time.time()
    print(p, n, begin, time.strftime("%T"), flush=True)
    with tmp.open("ab") as f:
        f.truncate(begin * size)
        for i in range(begin, n, batch):
            raw = encode(model, wav[i : i + batch])
            h = raw.astype("f2")
            if not np.isfinite(h).all():
                raise ValueError("invalid representation")
            h.tofile(f)
            done = i + len(h)
            if i == begin or (i - begin) % (24 * batch) == 0 or done == n:
                print(
                    p,
                    done,
                    n,
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    if tmp.stat().st_size != size * n:
        raise ValueError("frame shape")
    tmp.replace(final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = Specialist("atst", args.device)
    check(model)
    for name in args.parts:
        write(name, model, args.batch)
