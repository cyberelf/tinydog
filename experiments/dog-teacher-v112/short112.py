"""Does isolating the last 480 ms prevent a detector from relying on clip starts?"""

from argparse import ArgumentParser
import json
from pathlib import Path
import time
import numpy as np
import torch
from cache11 import index, waves
from rolling103 import TRAIN, DEV, LOCKED, ends
from semantic import Semantic

ROOT = Path(__file__).resolve().parent
TMP = Path("local112")
MODELS = ROOT / "models"
RES = ROOT / "results"
W = 7680
H = 3960
MODES = ["center", "norm", "repeat", "new"]


def prepare(x, idx, mode):
    raw = np.lib.stride_tricks.sliding_window_view(np.pad(x, (W, 0)), W)[idx].copy()
    if mode in ["norm", "repeat", "new"]:
        raw -= raw.mean(1, keepdims=True)
        power = np.sqrt(np.mean(raw**2, 1, keepdims=True))
        raw *= np.clip(0.060 / np.maximum(power, 1e-7), 0.15, 20.0)
    if mode == "new":
        prev = np.lib.stride_tricks.sliding_window_view(np.pad(x, (2 * W, 0)), W)[
            idx
        ].copy()
        # Use relative subband energy to attenuate persistent stationary sounds.
        p = abs(np.fft.rfft(prev, axis=1))
        r = np.fft.rfft(raw, axis=1)
        q = p * np.clip(0.06 / np.maximum(power, 1e-7), 0.15, 20.0)
        u = abs(r) ** 2 / (abs(r) ** 2 + q**2 + 1e-8)
        raw = np.fft.irfft(r * (0.30 + 0.70 * u), n=W, axis=1).astype("f")
    if mode == "repeat":
        return np.tile(raw, (1, 3))[:, :16000].copy()
    return np.pad(raw, ((0, 0), (H, 16000 - W - H)))


def encode(net, b):
    p, x = net.infer(b)
    t = np.log(0.00001 + p) - np.log(1.00001 - p)
    return np.column_stack([t[:, 67:81], t[:, [0, 36, 38, 40, 41, 132]], x, t])


def verify(net, kind):
    g = np.random.default_rng(11201)
    x = g.normal(size=50094).astype("f") * 0.012
    t = ends(len(x))
    a = prepare(x, t, kind)
    for j, v in enumerate(t):
        np.testing.assert_allclose(
            a[j], prepare(x[:v], np.array([v]), kind)[0], rtol=1e-5, atol=1e-6
        )
    y = x.copy()
    y[16000:] = g.normal(size=len(x) - 16000)
    b = prepare(y, t, kind)
    m = t <= 16000
    u = encode(net, a)
    v = encode(net, b)
    err = float(np.max(abs(u[m] - v[m])))
    if err > 1e-5 or np.allclose(u[~m], v[~m]):
        raise ValueError("prefix")
    return dict(
        prefixes=len(t),
        past=int(m.sum()),
        worst=err,
        span=W * (2 if kind == "new" else 1),
    )


def run(net, p, kind, batch):
    out = TMP / kind
    out.mkdir(parents=True, exist_ok=True)
    n = np.array([z[1] for z in index(p)["files"]])
    c = (n + 1599) // 1600
    dest = out / f"{p}.npy"
    shape = (int(c.sum()), 1565)
    if dest.exists():
        if np.load(dest, mmap_mode="r").shape != shape:
            raise ValueError("file")
        return
    part = out / f"{p}.part.npy"
    store = np.lib.format.open_memmap(part, mode="w+", dtype="f2", shape=shape)
    pos = 0
    queue = []
    start = time.time()

    def flush():
        nonlocal pos
        x = np.concatenate(queue)
        for k in range(0, len(x), batch):
            a = encode(net, x[k : k + batch])
            if not np.isfinite(a).all() or abs(a).max() > 64000:
                raise ValueError("range")
            store[pos : pos + len(a)] = a
            pos += len(a)
        queue.clear()

    for i, (_, wave) in enumerate(waves(p)):
        if n[i] != len(wave):
            raise ValueError("input")
        queue.append(prepare(wave, ends(len(wave)), kind))
        if sum(map(len, queue)) >= batch * 2:
            flush()
        if (i + 1) % 128 == 0 or i + 1 == len(n):
            if queue:
                flush()
            if pos != int(c[: i + 1].sum()):
                raise ValueError("ticks")
            print(
                kind,
                p,
                i + 1,
                len(n),
                pos,
                round(time.time() - start, 2),
                time.strftime("%T"),
                flush=True,
            )
    store.flush()
    del store
    part.replace(dest)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=DEV + TRAIN + LOCKED)
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--views", choices=MODES, nargs="+", default=["norm"])
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--device", choices=["mps", "cpu"], default="mps")
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = Semantic(a.v8 / "yamnet.h5", a.device)
    RES.mkdir(exist_ok=True)
    for k in a.views:
        result = verify(net, k)
        print(k, result, flush=True)
        (RES / f"prefix112_{k}_{a.device}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        for p in a.parts:
            run(net, p, k, a.batch)
