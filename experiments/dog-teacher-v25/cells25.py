"""Build a 100 ms grid from 20/40 ms observations and check exact overlap labels."""

import argparse
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from coarse21 import cues
from data17 import make_features
from learn13 import refs
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TRAIN = ("strong", "room", "animal", "extra")
WIDTH = (1, 5, 10)


def layout(p):
    files = index(p)["files"]
    n = np.array([r[1] for r in files])
    lengths = (n + 1599) // 1600
    start = np.cumsum(lengths) - lengths
    return files, n, lengths, start


def features(p):
    files, n, lengths, start = layout(p)
    path = CACHE / p / "tenth25.npy"
    if not path.exists():
        x = make_features(p)
        v, r = [
            np.load(CACHE / p / (k + "18.npy"), mmap_mode="r")
            for k in ("eff", "repeat")
        ]
        if not len(x) == len(v) == len(r):
            raise ValueError("data length")
        f = None
        for j in range(0, len(files), 18):
            sub = files[j : j + 18]
            beg, end = sub[0][2], sub[-1][3]
            a = x[beg:end].astype("f")
            key, full = cues(a, v[beg:end].astype("f"), r[beg:end].astype("f"))
            # Each 40 ms source has two 20 ms groups of finer acoustic features.
            fine = a[:, 252:364].reshape(-1, 2, 28)
            onset = fine.mean(1)
            onset[:, 0] = fine[:, :, 0].max(1)
            onset = np.column_stack([onset, a[:, 364:428].reshape(-1, 32)])
            parts = []
            for idx, (_, ns, l, b) in enumerate(sub, j):
                pos = np.arange(int(lengths[idx]) * 5).reshape(-1, 5)
                parts.append(2 * (l - beg) + np.minimum(pos, 2 * (b - l) - 1))
            ti = np.vstack(parts)
            i = ti // 2
            local = key[i]
            cue = full[i]
            pulse = onset[ti]
            out = np.column_stack(
                [
                    cue.mean(1),
                    cue.max(1),
                    local[:, 0],
                    local[:, -1],
                    local.std(1),
                    pulse.mean(1),
                    pulse.max(1),
                    pulse[:, 0] - pulse[:, -1],
                    pulse.std(1),
                ]
            )
            if not np.isfinite(out).all():
                raise ValueError("nonfinite feature")
            if f is None:
                f = np.lib.format.open_memmap(
                    path.with_suffix(".part.npy"),
                    mode="w+",
                    dtype="f2",
                    shape=(int(lengths.sum()), out.shape[1]),
                )
            f[start[j] : start[j] + len(out)] = out
        f.flush()
        del f
        path.with_suffix(".part.npy").replace(path)
    view = np.load(path, mmap_mode="r")
    if len(view) != lengths.sum():
        raise ValueError("bad grid")
    return view


def target(p):
    if p not in TRAIN:
        raise ValueError("training labels only")
    files, n, lengths, start = layout(p)
    gold = refs(p)
    values = []
    for i, m in enumerate(lengths):
        t = np.arange(m)
        y = np.zeros((m, 3), bool)
        spans = np.array(WIDTH)
        available = (t[:, None] + spans[None, :]) * 1600 <= n[i]
        available[:, 0] = True
        available[0] = True
        for a, b in gold[i]["broad"]:
            y |= (t[:, None] / 10.0 < b) & ((t[:, None] + spans) / 10.0 > a)
        one = y[::5, 2][available[::5, 2]]
        if not np.array_equal(one, wins(gold[i]["broad"], n[i])):
            raise ValueError("evaluation-grid mismatch")
        for k, L in enumerate(WIDTH[1:], 1):
            if m >= L:
                if not np.array_equal(
                    np.lib.stride_tricks.sliding_window_view(y[:, 0], L).any(1),
                    y[: m - L + 1, k],
                ):
                    raise ValueError("union mismatch")
        values.append(np.column_stack([y, available]))
    return np.vstack(values).astype("f")


def training(p):
    x = features(p)
    y = target(p)
    files, n, lengths, start = layout(p)
    keep = usable(p)
    # Exclude whole flagged examples before normalization or supervised learning.
    ok = np.repeat(keep, lengths)
    hit = np.maximum.reduceat(y[:, 0], start)[keep]
    return x[ok].astype("f"), y[ok], lengths[keep], hit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for p in ap.parse_args().parts:
        v = features(p)
        if p in TRAIN:
            q = target(p)
            if len(q) != len(v):
                raise ValueError("grid")
        print(p, v.shape, time.strftime("%T"), flush=True)
