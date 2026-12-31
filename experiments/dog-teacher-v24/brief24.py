"""Cross-check very short archive fragments with 64 ms spectral fingerprints.
Unlike the longer excerpt scan, these sounds are only used for exclusion.
"""

import argparse
import io
import json
import tarfile
from collections import Counter

import numpy as np
import soundfile as sf
import torch
from assets24 import RES, STORE, checked
from cache11 import waves
from corpus24 import inputs, manifest
from learning import save
from scipy.fft import rfft
from scipy.signal import fftconvolve

N = 1024
H = 128


def fingerprint(x):
    f = np.lib.stride_tricks.sliding_window_view(x, N)[::H]
    y = abs(rfft(f * np.hanning(N).astype("f"), workers=1))[:, 4:452]
    q = (y**2).reshape(len(y), 112, 4).mean(2)
    z = 10 * np.log10(q + 1.0e-14)
    z = np.maximum(z, z.max(1, keepdims=True) - 48)
    v = z - z.mean(1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-6), q.mean(1)


def source():
    m = manifest()
    known = json.loads((STORE / "family24.json").read_text())
    control = {r["name"] for r in known}
    out = []
    with tarfile.open(checked("sequences"), "r|") as tar:
        for f in tar:
            k = f.name.removeprefix("./")
            if k not in m or (m[k]["duration"] >= 0.32 and k not in control):
                continue
            if not f.isfile() or f.size > 8_000_000:
                raise ValueError("archive")
            x, sr = sf.read(io.BytesIO(tar.extractfile(f).read()), dtype="float32")
            if x.ndim != 1 or sr != 16000 or not np.isfinite(x).all():
                raise ValueError("audio")
            if k in control:
                # A positive control from a longer file is not necessarily shared at every instant.
                start = int(np.argmax(np.convolve(x**2, np.ones(3072, "f"), "valid")))
                x = x[start : start + 3072]
            out.append((k, x, k in control))
    return out, m


def verify(x, y, offset):
    length = len(x)
    radius = 192
    base = offset + 6000 - radius
    s = y[base : base + length + 2 * radius]
    x = x.astype("d") - float(x.mean())
    norm = np.r_[0.0, np.cumsum(s * s)]
    dc = np.r_[0.0, np.cumsum(s)]
    power = norm[length:] - norm[:-length] - (dc[length:] - dc[:-length]) ** 2 / length
    c = fftconvolve(s, x[::-1], mode="valid") / np.sqrt(
        np.maximum(1.0e-15, (x @ x) * power)
    )
    k = int(np.argmax(abs(c)))
    if abs(c[k]) < (0.925 if length < 2560 else 0.84):
        return None
    match = s[k : k + length]
    # require correlated activity in separate frequency bands
    a, b = [rfft(np.hanning(length) * v) for v in [x, match * np.sign(c[k])]]
    bands = np.array([75, 320, 660, 1320, 2640, 6600]) * length // 16000
    n = 0
    for i, j in zip(bands[:-1], bands[1:]):
        aa, bb = a[i:j], b[i:j]
        q = np.linalg.norm(aa) * np.linalg.norm(bb)
        if q > 1.0e-7 and np.vdot(aa, bb).real > 0.76 * q:
            n += 1
    if n < 3:
        return None
    return float(c[k])


def search(device, raw):
    row = []
    desc = []
    for i, (k, x, ctrl) in enumerate(raw):
        f, p = fingerprint(x)
        picks = np.unique([0, len(p) // 2, len(p) - 1, p.argmax()])
        for t in picks:
            if p[t] > 1.0e-10:
                row.append((i, int(t * H)))
                desc.append(f[t])
    q = torch.tensor(np.vstack(desc), device=device)
    links = []
    print(len(raw), len(row), flush=True)
    for part in ["valid", "test"]:
        target = []
        vals = []
        for i, (_, x) in enumerate(waves(part)):
            r, _ = fingerprint(x)
            audio = np.pad(x.astype("d"), (6000, 6000))
            target.extend((i, t * H, audio) for t in range(len(r)))
            vals.append(r)
        a = torch.tensor(np.vstack(vals), device=device).T.contiguous()
        print(part, a.shape, flush=True)
        hi = torch.full((len(q), 8), -1.0, device=device)
        idx = torch.zeros_like(hi, dtype=torch.long)
        # Accumulate the eight closest reference frames, using bounded products.
        for lo in range(0, a.size(1), 16384):
            hi1 = []
            idx1 = []
            for j in range(0, len(q), 1024):
                samp = q[j : j + 1024] @ a[:, lo : lo + 16384]
                s, u = torch.topk(samp, 8, dim=1)
                hi1.append(s)
                idx1.append(u + lo)
            hi, rank = torch.topk(torch.cat([hi, torch.cat(hi1)], dim=1), 8, dim=1)
            idx = torch.cat([idx, torch.cat(idx1)], dim=1).gather(1, rank)
        score = hi.cpu().numpy()
        ids = idx.cpu().numpy()
        used = set()
        for j, k in zip(*np.nonzero(score >= 0.925)):
            i, t0 = row[j]
            u, t1, pad = target[ids[j, k]]
            if (i, u) in used:
                continue
            name, x, ctrl = raw[i]
            r = verify(x, pad, t1 - t0)
            if r is not None:
                used.add((i, u))
                links.append(dict(name=name, control=ctrl, p=part, ref=u, score=r))
        print("found", part, len(used), flush=True)
    return links


def check(device):
    raw, m = source()
    links = search(device, raw)
    save(links, STORE / "brief24.json")
    old = np.load(STORE / "accept24.npy")
    rows, _ = inputs()
    short = [x for x in links if not x["control"]]
    bad = {m[r["name"]]["dog"] for r in short}
    keep = old & np.array([r["dog"] not in bad for r in rows])
    np.save(STORE / "final24.npy", keep)
    n = sum(item[-1] for item in raw)
    pos = len({z["name"] for z in links if z["control"]})
    if len(raw) - n != 2750 or n == 0 or pos == 0:
        raise ValueError("audit check failed")
    res = dict(
        very_short=len(raw) - n,
        positive_control=n,
        detected_control=pos,
        matches=dict(Counter(z["p"] for z in short)),
        sequences=len({r["name"] for r in short}),
        dogs=len(bad),
        newly_excluded=int((old & ~keep).sum()),
        kept=int(keep.sum()),
    )
    save(res, RES / "brief24.json")
    print(res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    check(ap.parse_args().device)
