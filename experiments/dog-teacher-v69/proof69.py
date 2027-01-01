"""Compare waveforms and pre-sigmoid masks to the official ResUNet30 implementation."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from assets69 import RES
from learning import save
from metal69 import Separator, fourier, parameters, rebuild


def stats(x, y):
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("shape or data")
    return dict(
        absolute=float(abs(x - y).max()),
        relative=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
    )


@torch.inference_mode()
def proof(folder):
    from models.resunet import ResUNet30

    torch.set_num_threads(2)
    mx.set_cache_limit(180 * 1024**2)
    state, q = parameters(folder)
    reference = ResUNet30(1, 1, 512).eval()
    reference.load_state_dict(state, strict=True, assign=True)
    saved = []
    reference.base.after_conv.register_forward_hook(
        lambda m, x, y: saved.append(y.cpu().numpy())
    )
    n = 50771
    t = np.arange(n) / 32000.0
    rng = np.random.default_rng(691)
    wave = 0.02 * rng.normal(size=(2, n)) + np.exp(
        -(((t - 0.51) / 0.085) ** 2)
    ) * 0.1 * np.cos(2 * np.pi * (530 * t + 311 * t**2))
    wave = wave.astype("f")
    reference_output = reference(
        dict(
            mixture=torch.tensor(wave[:, None]),
            condition=torch.tensor(np.repeat(q[:1], 2, axis=0)),
        )
    )["waveform"][:, 0].numpy()
    ft = fourier(wave)
    expected = np.pad(
        saved[0].transpose(0, 2, 3, 1)[:, : ft.shape[1]],
        [(0, 0), (0, 0), (0, 1), (0, 0)],
    )
    out = {"fft": stats(reference_output, rebuild(ft, expected, n))}
    print(out, flush=True)
    for name, half in [("full", False), ("half", True)]:
        net = Separator(state, q, half)
        result = np.array(net.mask(ft.abs().clamp_min(1.0e-5).numpy(), 0))
        sep = rebuild(ft, result, n)
        out[name] = dict(
            wave=stats(reference_output, sep), mask=stats(expected, result)
        )
        print(name, out[name], flush=True)
        del net
        mx.clear_cache()
    if (
        out["fft"]["relative"] > 3e-4
        or out["full"]["mask"]["relative"] > 1e-4
        or out["half"]["mask"]["relative"] > 0.03
    ):
        raise ValueError("parity")
    save(out, RES / "parity69.json")
    net = Separator(state, q, True)
    signal = np.pad(wave[:1], [(0, 0), (0, 320000 - n)])
    for i in range(3):
        start = time.monotonic()
        a = net.infer(signal, 0)
        print(
            i,
            time.monotonic() - start,
            float(np.linalg.norm(a)),
            mx.get_peak_memory() / 2**30,
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    proof(ap.parse_args().assets)
