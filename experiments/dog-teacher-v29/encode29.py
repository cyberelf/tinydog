"""Stitch 20 ms frames inside each recording and cache four taps on a 100 ms grid."""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE, index
from cells25 import layout
from speech29 import DIM, Bank, encoder, weights


def timeline(p):
    m = index(p)
    files, n, lengths, start = layout(p)
    rows = m["chunks"]
    cuts = [0]
    for i, (_, ns, a, b) in enumerate(files):
        if rows[cuts[-1]][0] != a:
            raise ValueError("file start")
        pos = cuts[-1]
        j = a
        while j < b:
            l, r, ls, rs = rows[pos]
            if l != j or r - l != rs - ls or ls < 0 or rs > 250:
                raise ValueError("chunks")
            j = r
            pos += 1
        if j != b or b - a != (ns + 639) // 640:
            raise ValueError("timeline")
        cuts.append(pos)
    if cuts[-1] != len(rows):
        raise ValueError("chunks left")
    return rows, np.array(cuts), n, lengths, start


def compress(rows, ns, feat):
    # Cache order is [block,20 ms sample,feature]. Never mix two recordings.
    pieces = [u[2 * l : 2 * r] for (_, _, l, r), u in zip(rows, feat, strict=True)]
    n = (int(ns) + 319) // 320
    x = np.vstack(pieces)
    if not n <= len(x) <= n + 1:
        raise ValueError("alignment")
    x = x[:n]
    groups = np.arange(0, n, 5)
    lens = np.minimum(5, n - groups)
    return np.add.reduceat(x, groups, axis=0) / lens[:, None].astype("f")


def matrix(p):
    r = np.load(CACHE / p / "speech29.npy", mmap_mode="r")
    if r.shape != (int(layout(p)[2].sum()), DIM):
        raise ValueError("matrix")
    return r


def run(p, device, net, mel, batch):
    root = CACHE / p
    dest = root / "speech29.npy"
    partial = root / "speech29.partial.npy"
    marker = root / "speech29.position"
    if dest.is_file():
        matrix(p)
        return
    rows, cuts, n, lengths, start = timeline(p)
    base = 0
    if marker.is_file():
        ck = json.loads(marker.read_text())
        if ck["device"] != device or ck["batch"] != batch:
            raise ValueError("different device")
        base = ck["completed"]
    x = np.memmap(root / "pcm.bin", dtype="f", mode="r").reshape(-1, 160000)
    if len(x) != len(rows):
        raise ValueError("audio")
    output = np.lib.format.open_memmap(
        partial,
        mode="r+" if base else "w+",
        dtype="f2",
        shape=(int(lengths.sum()), DIM),
    )
    t = time.time()
    last = base
    print(p, len(n), len(x), base, time.strftime("%T"), flush=True)
    for k in range(base, len(n), batch):
        end = min(len(n), k + batch)
        a, b = cuts[k], cuts[end]
        data = []
        for j in range(a, b, batch):
            spec = mel.encode(x[j : min(b, j + batch)].copy())
            data.extend(net.infer(spec))
        if len(data) != b - a:
            raise ValueError("output")
        for i in range(k, end):
            l, r = cuts[i : i + 2]
            y = compress(rows[l:r], n[i], data[l - a : r - a])
            if (
                y.shape != (lengths[i], DIM)
                or not np.isfinite(y).all()
                or np.max(abs(y)) > 64000
            ):
                raise ValueError("unstable encoder")
            output[start[i] : start[i] + len(y)] = y
        if end - last >= 64 or end == len(n) or k == base:
            output.flush()
            marker.with_suffix(".tmp").write_text(
                json.dumps({"device": device, "batch": batch, "completed": end})
            )
            marker.with_suffix(".tmp").replace(marker)
            last = end
            print(
                p,
                end,
                len(n),
                round(time.time() - t, 2),
                time.strftime("%T"),
                flush=True,
            )
    del output
    partial.replace(dest)
    marker.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--device", choices=["cpu", "mps", "mlx", "half"], default="cpu")
    ap.add_argument("--batch", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = encoder(a.device, weights())
    mel = Bank()
    for p in a.parts:
        run(p, a.device, net, mel, a.batch)
