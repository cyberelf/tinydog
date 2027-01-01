"""Four layers from the frozen AF-Whisper encoder, mapped to 100 ms cells."""

import argparse
import json
import time

import numpy as np
import torch
from asset85 import RES, verify
from cache11 import CACHE
from cells25 import layout
from encode29 import compress, timeline
from listen85 import DIM, Mel, Metal


def matrix(p):
    r = np.load(CACHE / p / "af85.npy", mmap_mode="r")
    if r.shape != (int(layout(p)[2].sum()), DIM):
        raise ValueError("matrix")
    return r


def run(p, device, net, mel, batch):
    root = CACHE / p
    dest = root / "af85.npy"
    partial = root / "af85.partial.npy"
    marker = root / "af85.position"
    if dest.is_file():
        matrix(p)
        done = json.loads((root / "af85.meta").read_text())
        if done["device"] != device:
            raise ValueError("mixed precision")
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
        dtype="f",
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
        if end - last >= 32 or end == len(n) or k == base:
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
    (root / "af85.meta").write_text(marker.read_text())
    partial.replace(dest)
    marker.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["strong", "valid"])
    ap.add_argument("--precision", choices=["mixed", "full", "half"], default="full")
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(1)
    proofs = json.loads((RES / "proof85.json").read_text())
    if not proofs[a.precision]["passed"]:
        raise ValueError("unverified")
    net = Metal(verify("audio"), a.precision)
    m = Mel()
    for p in a.parts:
        run(p, a.precision, net, m, a.batch)
