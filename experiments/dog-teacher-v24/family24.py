"""Look for shared acoustic excerpts anywhere else in the same dog's archive.
The two Barkopedia holdouts are queried using sound only. No file or source IDs
from these benchmarks are consumed by the classifier or used for grouping.
"""

import argparse
import io
import json
import tarfile
import time
from collections import Counter

import numpy as np
import soundfile as sf
import torch
from assets24 import RES, STORE, checked
from cache11 import waves
from corpus24 import inputs, manifest
from learning import save
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.signal import fftconvolve

UNIT = 160
N = 32
WIDTH = N * UNIT
K = 8
HANN = np.hanning(512).astype("f")


def repr32(x):
    if len(x) < WIDTH:
        return np.empty(0, int), np.empty((0, 192), "f")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (256, 256)), 512)[
        ::UNIT
    ]
    y = abs(rfft(frames * HANN, workers=1))[:, 2:242]
    pool = np.mean((y * y).reshape(len(y), 24, 10), axis=2) + 1.0e-13
    level = 10 * np.log10(pool.mean(1))
    power = 10 * np.log10(pool)
    novelty = np.maximum(0, np.diff(power, axis=0, prepend=power[:1])).mean(1)
    dom = level + 1.4 * novelty
    salient = (dom == maximum_filter1d(dom, 15)) | (
        level == maximum_filter1d(level, 19)
    )
    i = np.flatnonzero(salient & (level > max(-64, level.max() - 36)))
    t = np.unique(i.clip(N // 2, len(level) - N // 2 - 1))
    x = power[t[:, None] + np.arange(-N // 2, N // 2)]
    x = np.maximum(x, x.max((1, 2), keepdims=True) - 40)
    x = x.reshape(len(t), 8, 4, 24).mean(2)
    x = x - x.mean(1, keepdims=True) * 0.78
    v = (x - x.mean((1, 2), keepdims=True)).reshape(len(t), 192)
    norm = np.linalg.norm(v, axis=1)
    ok = norm > 12
    return t[ok] * UNIT, v[ok] / norm[ok, None]


def reference(parts, device):
    rows = []
    values = []
    for part in parts:
        for i, (_, wave) in enumerate(waves(part)):
            ts, vec = repr32(wave)
            padded = np.pad(wave.astype("d"), (WIDTH, WIDTH))
            rows.extend((part, i, int(t), padded) for t in ts)
            values.append(vec)
    return rows, torch.tensor(np.vstack(values), device=device).T.contiguous()


def confirm(x, center, padded, t):
    gap = 720
    x = x[center - WIDTH // 2 : center + WIDTH // 2].astype("d")
    y = padded[t + WIDTH // 2 - gap : t + 3 * WIDTH // 2 + gap]
    x -= x.mean()
    ey = np.r_[0.0, np.cumsum(y * y)]
    sy = np.r_[0.0, np.cumsum(y)]
    power = ey[WIDTH:] - ey[:-WIDTH] - (sy[WIDTH:] - sy[:-WIDTH]) ** 2 / WIDTH
    c = fftconvolve(y, x[::-1], mode="valid") / np.sqrt(
        np.maximum(1.0e-14, power * (x @ x))
    )
    j = int(np.argmax(abs(c)))
    if abs(c[j]) < 0.79:
        return None
    v = y[j : j + WIDTH]
    a = x.reshape(8, -1)
    b = ((v - v.mean()) * np.sign(c[j])).reshape(8, -1)
    rms = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    rho = (a * b).sum(1) / np.maximum(rms, 1.0e-10)
    active = (rms > rms.max() * 0.001) & (rho > 0.68)
    if active.sum() < 4:
        return None
    spec = [rfft(z * np.hanning(z.shape[1])) for z in [a, b]]
    lags = np.array([3, 15, 30, 70, 130, 290])
    bands = []
    for left, right in zip(lags[:-1], lags[1:]):
        f, g = [z[:, left:right] for z in spec]
        energy = np.sqrt((abs(f) ** 2).sum(1) * (abs(g) ** 2).sum(1))
        agree = (f * g.conj()).real.sum(1) / np.maximum(energy, 1.0e-12)
        bands.append((agree > 0.65) & (energy > rms.max() * 0.01))
    if (active & (np.sum(bands, 0) >= 3)).sum() < 3 and abs(c[j]) < 0.94:
        return None
    return round(float(c[j]), 6)


def search(batch, ref, device):
    rows, model = ref
    pairs = []
    values = []
    for i, (_, wave) in enumerate(batch):
        ts, vec = repr32(wave)
        pairs.extend((i, t) for t in ts)
        values.append(vec)
    out = {}
    matrix = np.vstack(values)
    for k in range(0, len(pairs), 1024):
        q = torch.tensor(matrix[k : k + 1024], device=device)
        # modest blocks bound peak allocation on shared-memory GPUs
        sc, ix = torch.topk(q @ model, k=K, dim=1)
        sc = sc.cpu().numpy()
        ix = ix.cpu().numpy()
        for a, b in zip(*np.nonzero(sc >= 0.825)):
            i, center = pairs[k + a]
            name, wave = batch[i]
            p, u, t, snd = rows[ix[a, b]]
            key = (name, p, u)
            if key in out:
                continue
            score = confirm(wave, center, snd, t)
            if score is not None:
                out[key] = score
    return [dict(name=name, p=p, ref=u, corr=s) for (name, p, u), s in out.items()]


def run(device):
    m = manifest()
    ref = reference(["valid", "test"], device)
    print("reference", len(ref[0]), time.strftime("%T"), flush=True)
    todo = []
    links = []
    done = 0
    n = 0
    seen = set()
    with tarfile.open(checked("sequences"), "r|") as tar:
        for f in tar:
            name = f.name.removeprefix("./")
            if name not in m:
                continue
            if not f.isfile() or f.size > 8_000_000 or name in seen:
                raise ValueError("archive")
            seen.add(name)
            x, sr = sf.read(io.BytesIO(tar.extractfile(f).read()), dtype="float32")
            if x.ndim != 1 or sr != 16000 or not np.isfinite(x).all():
                raise ValueError("audio")
            if len(x) < WIDTH:
                continue
            todo.append((name, x))
            n += len(x)
            if n > 16000 * 700:
                links.extend(search(todo, ref, device))
                done += len(todo)
                print(done, len(links), time.strftime("%T"), flush=True)
                todo = []
                n = 0
    if todo:
        links.extend(search(todo, ref, device))
        done += len(todo)
    if set(m) != seen:
        raise ValueError("incomplete scan")
    save(links, STORE / "family24.json")
    bad = {m[r["name"]]["dog"] for r in links}
    a, _ = inputs()
    good = np.load(STORE / "screen24.npy")
    prior = json.loads((STORE / "links24.json").read_text())
    known = {a[r["a"][1]]["name"] for r in prior if r["b"][0] in ("valid", "test")}
    hits = {r["name"] for r in links}
    keep = good & np.array([x["dog"] not in bad for x in a])
    np.save(STORE / "accept24.npy", keep)
    result = dict(
        archive=len(m),
        compared=done,
        short=len(m) - done,
        matches=dict(Counter(r["p"] for r in links)),
        linked_sequences=len(hits),
        linked_dogs=len(bad),
        known=len(known),
        rediscovered=len(hits & known),
        kept_dogs=len({r["dog"] for r, k in zip(a, keep, strict=True) if k}),
        kept=int(keep.sum()),
    )
    save(result, RES / "family24.json")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    run(parser.parse_args().device)
