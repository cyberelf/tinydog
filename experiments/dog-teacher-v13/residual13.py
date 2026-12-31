"""Create a complementary acoustic view. Never discard the original signal.
Speech enhancement is used as a soft mask, not as a reliable dog separator.
The mask resets on every 10s block, even where two blocks overlap.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import fft, signal
from scipy.ndimage import uniform_filter1d

SHA = "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
G = Path("cache10")
FRAME = 512
STEP = 256
WIN = np.sqrt(signal.windows.hann(FRAME, sym=False)).astype("f")
N = 160000
NET = None
PCM = None


def prepare(assets):
    model = Path(assets) / "gtcrn_simple.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != SHA:
        raise ValueError(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])


def mask(net, x):
    inputs = net.get_inputs()
    cache = [np.zeros(q.shape, "f") for q in inputs[1:]]
    keys = [q.name for q in inputs]
    ri = np.ascontiguousarray(x).view("f").reshape(len(x), 1, 257, 1, 2)
    est = np.empty_like(x)
    for i, frame in enumerate(ri):
        y, *cache = net.run(None, dict(zip(keys, [frame, *cache], strict=True)))
        est[i] = y.reshape(-1).view("complex64")
    return np.abs(est)


def augment(net, w):
    x = np.lib.stride_tricks.sliding_window_view(
        np.pad(w, (STEP, STEP), mode="reflect"), FRAME
    )[::STEP]
    z = fft.rfft(x * WIN)
    power = abs(z)
    eps = max(1.0e-7, float(power.max()) * 1e-5)
    speech = mask(net, z)
    mag = uniform_filter1d(power, 3, axis=0)
    gain = np.clip(uniform_filter1d(speech, 3, axis=0) / (mag + eps), 0, 1)
    noise = np.percentile(power, 35, axis=0).astype("f")
    foreground = np.clip(1.0 - 1.28 * noise[None, :] / (power + eps), 0, 1)
    residual = 0.04 + 0.96 * (1.0 - gain) ** 1.4
    # Protect brief vocalizations with a conservative minimum gain.
    remix = residual * (0.28 + 0.72 * foreground)
    stationary = 0.10 + 0.9 * foreground**1.5
    out = []
    for weights in [remix, stationary]:
        y = fft.irfft(z * weights) * WIN
        s = y[:-1, STEP:] + y[1:, :STEP]
        s = s.reshape(-1)
        peak = np.abs(s).max()
        target = np.max(np.abs(w))
        s *= min(9.0, max(1.0, target * 0.86 / (peak + 1e-7)))
        out.append(s)
    return np.stack(out)


def init(assets, pcm):
    global NET, PCM
    NET = prepare(assets)
    PCM = np.memmap(pcm, dtype="f", mode="r").reshape(-1, N)


def job(i):
    y = augment(NET, PCM[i])
    if y.shape != (2, N) or not np.isfinite(y).all():
        raise ValueError(i)
    return y.astype("f2")


def create(p, assets, workers=1):
    base = G / p
    n = len(json.loads((base / "manifest.json").read_text())["chunks"])
    d = base / "filtered13.bin"
    if d.is_file():
        assert d.stat().st_size == 4 * N * n
        return
    tmp = d.with_suffix(".partial")
    saved = tmp.stat().st_size // (4 * N) if tmp.exists() else 0
    if saved > n:
        raise ValueError("invalid partial")
    args = (str(assets), base / "pcm.bin")
    pool = None
    try:
        if workers > 1:
            pool = mp.get_context("spawn").Pool(
                workers, initializer=init, initargs=args
            )
            it = pool.imap(job, range(saved, n), chunksize=2)
        else:
            init(*args)
            it = map(job, range(saved, n))
        start = time.time()
        with tmp.open("ab") as f:
            f.truncate(saved * 4 * N)
            for i, y in enumerate(it, saved + 1):
                y.tofile(f)
                if i == 1 or i % 100 == 0 or i == n:
                    print(
                        p,
                        i,
                        n,
                        round(time.time() - start, 1),
                        time.strftime("%T"),
                        flush=True,
                    )
        assert tmp.stat().st_size == n * 4 * N
        tmp.replace(d)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    a = ap.parse_args()
    for part in a.parts:
        create(part, a.assets, a.workers)
