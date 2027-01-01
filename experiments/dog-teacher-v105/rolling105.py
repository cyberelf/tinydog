"""Trailing CED tokens and labels at the same 100 ms emission times as V103."""

import argparse
import time
from pathlib import Path
import json
import numpy as np
import torch
from ced11 import CED
from cache11 import index, waves
from rolling103 import DEV, TRAIN, LOCKED, SR, ends

LENGTH = 20480
ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local105")


def crop(x, idx):
    buf = np.pad(x, (LENGTH, 0))
    return np.lib.stride_tricks.sliding_window_view(buf, LENGTH)[idx]


def encode(net, batch):
    y = net.frames(batch)
    if y.shape[1:] != (8, 768):
        raise ValueError(y.shape)
    recent = y[:, -2:].mean(1)
    avg = y.mean(1)
    # Full, recent and last-patch evidence. Attention sees only this prefix.
    v = np.column_stack([net.logits(avg), net.logits(recent), net.logits(y[:, -1])])
    features = np.column_stack([v, avg.numpy(), recent.numpy()])
    if not np.isfinite(features).all() or np.max(abs(features)) > 64000:
        raise ValueError("non-finite CED")
    return features


def check(net):
    rng = np.random.default_rng(10501)
    x = (0.14 * rng.normal(size=SR * 4 + 13)).astype("f")
    u = ends(len(x))
    a = crop(x, u)
    for j, t in enumerate(u):
        np.testing.assert_array_equal(a[j], crop(x[:t], np.array([t]))[0])
    y = x.copy()
    t = 2 * SR
    y[t:] = 0.0
    b = crop(y, u)
    m = u <= t
    np.testing.assert_array_equal(a[m], b[m])
    left = encode(net, a)
    right = encode(net, b)
    gap = float(np.max(abs(left[m] - right[m])))
    batch = encode(net, a[:1])
    scale = float(np.linalg.norm(batch - left[:1]) / np.linalg.norm(batch))
    if gap > 1e-5 or scale > 0.01 or np.max(abs(left[~m] - right[~m])) == 0:
        raise ValueError(("prefix", gap, scale))
    return dict(
        events=int(m.sum()),
        later=int((~m).sum()),
        batch_vs_single=scale,
        earlier_max=gap,
    )


def run(net, p, size):
    n = np.array([r[1] for r in index(p)["files"]])
    counts = np.array([len(ends(k)) for k in n])
    dest = TMP / (p + ".npy")
    meta = TMP / (p + ".json")
    temp = TMP / (p + ".partial.npy")
    dim = 1536 + len(net.head[1]) * 3
    shape = (int(counts.sum()), dim)
    if dest.exists():
        if not meta.exists() or np.load(dest, mmap_mode="r").shape != shape:
            raise ValueError("missing metadata")
        return
    pos = 0
    if meta.exists():
        data = json.loads(meta.read_text())
        if data["device"] != net.device or data["batch"] != size:
            raise ValueError("changed settings")
        pos = data["files"]
    ptr = int(counts[:pos].sum())
    out = np.lib.format.open_memmap(
        temp, mode="r+" if meta.exists() else "w+", dtype="f2", shape=shape
    )
    if out.shape != shape:
        raise ValueError("resume")
    q = []
    t = time.time()
    print("start", p, pos, len(n), shape, flush=True)

    def flush():
        nonlocal ptr
        if not q:
            return
        a = np.concatenate(q)
        for k in range(0, len(a), size):
            h = encode(net, a[k : k + size])
            out[ptr : ptr + len(h)] = h
            ptr += len(h)
        q.clear()

    for i, (_, x) in enumerate(waves(p)):
        if i < pos:
            continue
        if len(x) != n[i]:
            raise ValueError("duration")
        q.append(crop(x, ends(len(x))))
        if sum(map(len, q)) >= 2 * size:
            flush()
        if i + 1 == len(n) or (i + 1) % 64 == 0 or i == pos:
            flush()
            if ptr != counts[: i + 1].sum():
                raise ValueError("ticks")
            out.flush()
            marker = meta.with_suffix(".tmp")
            marker.write_text(
                json.dumps(dict(files=i + 1, batch=size, device=net.device))
            )
            marker.replace(meta)
            print(
                p,
                i + 1,
                len(n),
                ptr,
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
    if ptr != len(out):
        raise ValueError("coverage")
    del out
    temp.replace(dest)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("parts", nargs="+", choices=DEV + TRAIN + LOCKED)
    a.add_argument("--assets", type=Path, default=Path("models"))
    a.add_argument("--device", choices=["cpu", "mps"], default="mps")
    a.add_argument("--batch", type=int, default=96)
    args = a.parse_args()
    torch.set_num_threads(2)
    TMP.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    net = CED(args.assets, args.device)
    proof = check(net)
    print("proof", proof, flush=True)
    (RES / f"prefix105_{args.device}.json").write_text(
        json.dumps(proof, indent=2) + "\n"
    )
    for p in args.parts:
        run(net, p, args.batch)
