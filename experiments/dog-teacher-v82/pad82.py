"""Recompute four Whisper taps with short attention context and reflected padding."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, waves
from cells25 import layout
from encode29 import compress, matrix
from learning import save
from speech29 import DIM, Bank, Metal, weights

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
VARIANTS = ("tight", "short", "mirror", "loop")
MAX = 80000


def extend(x, mode):
    n = len(x)
    if not 1 <= n <= MAX:
        raise ValueError("duration")
    if mode in ("control", "tight", "short"):
        y = np.pad(x, (0, 160000 - n))
        k = {"control": 1500, "tight": ((n + 1599) // 1600) * 5, "short": 500}[mode]
        start = 0
    elif mode in ("mirror", "loop"):
        start = (160000 - n) // 640
        q = start * 320
        y = np.pad(
            x, (q, 160000 - q - n), mode="reflect" if mode == "mirror" else "wrap"
        )
        k = 500
    else:
        raise ValueError(mode)
    end = start + (n + 319) // 320
    if (
        end > k
        or y.shape != (160000,)
        or not np.array_equal(y[320 * start : 320 * start + n], x)
    ):
        raise ValueError("offset")
    return y, start, end, k


def pool(u, n):
    if len(u) != (n + 319) // 320:
        raise ValueError("length")
    st = np.arange(0, len(u), 5)
    x = np.add.reduceat(u, st, 0) / np.minimum(5, len(u) - st).astype("f")[:, None]
    return x.astype("f2")


def short(p):
    _, n, ln, offset = layout(p)
    idx = np.flatnonzero(n <= MAX)
    return idx, n, ln, offset


def cache(p, mode):
    return CACHE / p / ("pad82_" + mode + ".npy")


def read(p, mode):
    where, n, lengths, starts = short(p)
    if mode == "control":
        x = matrix(p)
        return np.concatenate([x[starts[i] : starts[i] + lengths[i]] for i in where])
    y = np.load(cache(p, mode), mmap_mode="r")
    if y.shape != (lengths[where].sum(), DIM):
        raise ValueError("shape")
    return y


class Bank82:
    def __init__(self):
        self.net = Metal(weights())
        self.pos = self.net.w["embed_positions.weight"]
        self.mel = Bank()

    def forward(self, signals, k):
        x = self.mel.encode(np.stack(signals))[:, :, : 2 * k]
        self.net.w["embed_positions.weight"] = self.pos[:k]
        try:
            return self.net.infer(x)
        finally:
            self.net.w["embed_positions.weight"] = self.pos


def encode(p, model, mode, batch):
    start = time.time()
    index, n, lengths, starts = short(p)
    is_check = mode == "control"
    if is_check:
        index = index[:9]
        ref = matrix(p)
    elif cache(p, mode).is_file():
        read(p, mode)
        return
    if len(index) == 0:
        return
    where = set(index)
    sig = {i: v.copy() for i, (_, v) in enumerate(waves(p)) if i in where}
    groups = defaultdict(list)
    for i in index:
        groups[extend(sig[i], mode)[-1]].append(i)
    print(p, mode, len(index), len(groups), time.strftime("%T"), flush=True)
    final = lengths[index].cumsum() - lengths[index]
    out = np.full((lengths[index].sum(), DIM), np.nan, dtype="f2")
    dest = dict(zip(index, final, strict=True))
    count = 0
    for k, group in sorted(groups.items()):
        for j in range(0, len(group), batch):
            ids = group[j : j + batch]
            inp = [extend(sig[i], mode) for i in ids]
            v = model.forward([r[0] for r in inp], k)
            for i, (_, a, b, _), r in zip(ids, inp, v, strict=True):
                u = pool(r[a:b], n[i])
                if is_check:
                    r0 = compress([(0, 0, 0, (n[i] + 639) // 640)], n[i], [r]).astype(
                        "f2"
                    )
                    if not np.array_equal(r0, u):
                        raise ValueError("pooling")
                out[dest[i] : dest[i] + lengths[i]] = u
            count += len(ids)
            if count % 160 < len(ids) or count == len(index):
                print(
                    count,
                    len(index),
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    if not np.isfinite(out).all():
        raise ValueError("nonfinite")
    if is_check:
        y = np.concatenate([ref[starts[i] : starts[i] + lengths[i]] for i in index])
        diff = out.astype("f") - y
        rel = float(np.linalg.norm(diff) / np.linalg.norm(y.astype("f")))
        print("control", rel, flush=True)
        if rel > 0.0015:
            raise ValueError("original")
        if p in ("valid", "strong"):
            save(
                dict(files=len(index), relative=rel, maximum=float(abs(diff).max())),
                RES / f"{p}_proof82.json",
            )
        return
    target = cache(p, mode)
    temp = target.with_suffix(".part.npy")
    np.save(temp, out)
    temp.replace(target)
    read(p, mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "strong"])
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["control", *VARIANTS],
        choices=["control", *VARIANTS],
    )
    ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(1)
    model = Bank82()
    for variant in a.variants:
        for p in a.parts:
            encode(p, model, variant, a.batch if variant != "control" else 3)
