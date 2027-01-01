"""Run the frozen ATST-Frame encoder again with restricted acoustic context."""

import argparse
import time

import numpy as np
import torch
from backbone import Encoder, spectrum, tokens, transformer
from cache11 import CACHE, index, waves
from tables11 import layout


def crops(wave, margin):
    if margin not in (0, 12):
        raise ValueError(margin)
    side = 640 * margin
    z = np.pad(wave, (side, side + max(0, 16000 - len(wave))))
    return np.lib.stride_tricks.sliding_window_view(z, 16000 + 2 * side)[::8000]


def patches(spec, w, length):
    n = len(spec)
    raw = (
        spec[:, 0, :, : 4 * length]
        .reshape(n, 64, length, 4)
        .transpose(1, 2)
        .reshape(n, length, 256)
    )
    start = 1 + (250 - length) // 2
    return (
        torch.nn.functional.linear(
            raw, w["patch_embed.patch_embed.weight"], w["patch_embed.patch_embed.bias"]
        )
        + w["pos_embed"][:, start : start + length]
    )


@torch.inference_mode()
def forward(net, wave):
    assert wave.ndim == 2 and wave.shape[1] % 640 == 0
    spec = spectrum(wave, "atst").to(net.device, net.dtype)
    n = wave.shape[1] // 640
    x = patches(spec, net.w, n)
    if n == 250:
        assert torch.equal(x, tokens(spec, "atst", net.w))
    return transformer(x, net.w, "atst")


@torch.inference_mode()
def reduced(net, wave, side):
    out = forward(net, wave)[:, side : side + 25].float()
    tags = out[:, :, 768:]
    assert tags.shape[1:] == (25, 20)
    peak = tags[:, :, :8].amax(2).argmax(1)
    best = out[torch.arange(len(out), device=out.device), peak, :768]
    result = torch.cat([tags.flatten(1), out[:, :, :768].mean(1), best], 1)
    y = result.half().cpu().numpy()
    if not np.isfinite(y).all():
        raise ValueError("non-finite crop")
    return y


def check(net):
    rng = np.random.default_rng(72)
    w = rng.normal(0, 0.06, 160000).astype("f")
    z = w.copy()
    z[:72000] *= -2
    z[88000:] *= -2
    x = np.stack([w, z])
    orig = net(x)
    v = forward(net, x).half().cpu().numpy()
    assert np.array_equal(v, orig)
    center = np.stack([crops(r, 0)[9] for r in x])
    assert np.array_equal(center[0], w[72000:88000])
    a = reduced(net, center, 0)
    assert np.array_equal(a[0], a[1])
    for n in [7000, 16000, 23999, 24000, 32000, 159999, 160000]:
        short = crops(w[:n], 0)
        wide = crops(w[:n], 12)
        assert len(short) == max(1, (n - 16000) // 8000 + 1)
        assert np.array_equal(short, wide[:, 7680:-7680])
    print(
        "10s equivalence, crop isolation, central alignment, edge padding OK",
        net.device,
        flush=True,
    )


def build(net, p, sides, batch):
    files = index(p)["files"]
    g = layout(files)[0]
    for side in sides:
        path = CACHE / p / f"crops45_{side}.npy"
        if path.exists():
            assert np.load(path, mmap_mode="r").shape == (len(g), 2036)
            continue
        start = time.monotonic()
        tmp = path.with_suffix(".pending")
        store = np.lib.format.open_memmap(
            tmp, mode="w+", dtype="f2", shape=(len(g), 2036)
        )
        buf = np.empty((batch, 16000 + 1280 * side), dtype="f")
        left = pos = 0
        for i, (name, wave) in enumerate(waves(p)):
            assert files[i][0] == name and files[i][1] == len(wave)
            chunk = crops(wave, side)
            assert g[pos + left] == g[pos + left + len(chunk) - 1] == i
            j = 0
            while j < len(chunk):
                size = min(batch - left, len(chunk) - j)
                buf[left : left + size] = chunk[j : j + size]
                left += size
                j += size
                if left == batch or (i == len(files) - 1 and j == len(chunk)):
                    store[pos : pos + left] = reduced(net, buf[:left], side)
                    pos += left
                    left = 0
                    if pos % (batch * 30) == 0 or pos == len(g):
                        print(
                            p,
                            side,
                            pos,
                            len(g),
                            round(time.monotonic() - start, 2),
                            time.strftime("%H:%M:%S"),
                            flush=True,
                        )
        assert pos == len(g) and left == 0
        store.flush()
        del store
        tmp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=80)
    ap.add_argument("--sides", nargs="+", type=int, default=[0, 12])
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = Encoder("atst", args.device)
    check(model)
    for part in args.parts:
        build(model, part, args.sides, args.batch)
