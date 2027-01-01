"""Streaming, trailing-only evidence. Batch inference never shares state across ticks."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from cache11 import index, waves
from semantic import Semantic

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local103")
SR = 16000
STEP = 1600
LENGTH = 96 * 160 + 240
DEV = ("valid", "cal", "anonymous72")
TRAIN = ("strong", "room", "animal", "extra", "background")
LOCKED = ("masked79_fresh", "masked79_test")


def ends(n):
    if n < 1:
        raise ValueError("empty clip")
    # An extra partial tick at EOF can be independently disabled by the evaluator.
    return np.r_[np.arange(STEP, n, STEP, dtype=np.int64), np.int64(n)]


def history(x, idx):
    p = idx[:, None] - LENGTH + np.arange(16000)
    if len(idx) == 0 or not (np.all(idx > 0) and idx.max() <= len(x)):
        raise ValueError("stop")
    m = (p >= 0) & (p < idx[:, None])
    # The 400 samples past the YAMNet analysis span are zeros by construction.
    return x[np.where(m, p, 0)] * m


def unit(net):
    rng = np.random.default_rng(10301)
    x = (0.06 * rng.normal(size=5 * SR + 7)).astype("f")
    t = ends(len(x))
    a = history(x, t)
    for i, n in enumerate(t):
        np.testing.assert_array_equal(a[i], history(x[:n], np.array([n]))[0])
    np.testing.assert_array_equal(a[:, -400:], np.zeros((len(a), 400)))
    n = 24112
    y = x.copy()
    y[n:] = rng.uniform(-1.0, 1.0, len(y) - n)
    b = history(y, t)
    np.testing.assert_array_equal(a[t <= n], b[t <= n])
    assert np.max(np.abs(a[t > n] - b[t > n])) > 0
    m, f = net.infer(a)
    u, v = net.infer(b)
    i = t <= n
    gap = max(np.max(abs(m[i] - u[i])), np.max(abs(f[i] - v[i])))
    if gap > 1.0e-5:
        raise ValueError("causality")
    base = history(x, np.array([LENGTH]))
    p, q = net.infer(np.stack([base[0], x[:SR]]))
    np.testing.assert_allclose(p[0], p[1], rtol=0, atol=2.0e-5)
    np.testing.assert_allclose(q[0], q[1], rtol=0, atol=2.0e-5)
    return dict(
        earlier=int(i.sum()), future=int((~i).sum()), prefixes=len(t), worst=float(gap)
    )


def load(part):
    with np.load(TMP / (part + ".npz"), allow_pickle=False) as d:
        return tuple(d[k] for k in ("lens", "counts", "prob", "embed"))


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(net, part, batch, device):
    dest = TMP / (part + ".npz")
    if dest.exists():
        raise ValueError("already cached")
    n = np.array([r[1] for r in index(part)["files"]])
    cnt = np.array([len(ends(k)) for k in n])
    prob = np.empty((cnt.sum(), 521), dtype="f")
    emb = np.empty((cnt.sum(), 1024), dtype="f2")
    ptr = 0
    queue = []
    t = time.time()

    def flush():
        nonlocal ptr
        if not queue:
            return
        block = np.concatenate(queue)
        for k in range(0, len(block), batch):
            raw, inter = net.infer(block[k : k + batch])
            j = ptr + len(raw)
            prob[ptr:j] = raw
            emb[ptr:j] = inter
            ptr = j
        queue.clear()

    for i, (_, x) in enumerate(waves(part)):
        if len(x) != n[i]:
            raise ValueError("duration")
        queue.append(history(x, ends(len(x))))
        if sum(map(len, queue)) >= batch * 2:
            flush()
        if i % 128 == 127:
            print(
                part,
                i + 1,
                len(n),
                ptr,
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
    flush()
    if ptr != cnt.sum() or not (np.isfinite(prob).all() and np.isfinite(emb).all()):
        raise ValueError("feature coverage")
    np.savez(
        dest.with_suffix(".partial.npz"),
        lens=n,
        counts=cnt,
        prob=prob,
        embed=emb,
        device=device,
    )
    dest.with_suffix(".partial.npz").replace(dest)
    print(
        part,
        len(n),
        int(ptr),
        round(time.time() - t, 2),
        time.strftime("%T"),
        flush=True,
    )


if __name__ == "__main__":
    import json

    ap = ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=TRAIN + DEV + LOCKED)
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--v8", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    TMP.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    network = Semantic(a.v8 / "yamnet.h5", a.device)
    result = unit(network)
    print(result, flush=True)
    (RES / f"causality103_{a.device}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for p in a.parts:
        run(network, p, a.batch, a.device)
