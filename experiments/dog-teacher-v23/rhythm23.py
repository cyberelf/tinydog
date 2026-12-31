"""Short breath texture and the regularity of repeated exhalations in a recording."""

import argparse
import time
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d
from cache11 import waves, CACHE
from fit12 import boundaries


def envelope(x):
    # 25 ms, 10 ms step. Use six fixed frequency bands plus vocal periodicity.
    n = (len(x) + 159) // 160
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (120, 120 + n * 160 - len(x))), 400
    )[::160]
    frames = frames - frames.mean(1, keepdims=True)
    spec = (
        np.square(
            np.abs(rfft(frames * np.hanning(400).astype("f"), n=512, axis=1, workers=1))
        )
        + 1e-10
    )
    bands = []
    for lo, hi in [(3, 9), (9, 20), (20, 36), (36, 66), (66, 130), (130, 245)]:
        w = spec[:, lo:hi]
        avg = np.log(w.mean(1))
        flat = np.log(w).mean(1) - avg
        bands.extend([avg, flat])
    k = np.column_stack(bands)
    z = k[:, ::2]
    f = k[:, 1::2]
    a = irfft(spec, n=512, axis=1, workers=1)[:, :185]
    a /= np.maximum(a[:, :1], 1e-8)
    voice = a[:, 20:154].max(1)
    low = z[:, :2].mean(1)
    high = z[:, 3:].mean(1)
    mid = z[:, 2:4].mean(1)
    noise = f[:, 2:].mean(1)
    tilt = high - low
    ratio = z - z.mean(1, keepdims=True)
    flux = np.linalg.norm(np.diff(ratio, axis=0, prepend=ratio[:1]), axis=1)
    # Center only against nearby energy, preserving intermittency and spectral tilt.
    band = np.column_stack([z, low, mid, high, tilt, noise, voice, flux])
    env = uniform_filter1d(band, 4, axis=0) - uniform_filter1d(band, 91, axis=0)
    broad = np.column_stack(
        [
            k,
            ratio,
            voice,
            flux,
            tilt,
            noise,
            mid,
            high - low,
            mid - low,
            mid - high,
            a[:, 7:20].max(1),
            a[:, 20:48].max(1),
            a[:, 48:90].max(1),
            a[:, 90:].max(1),
        ]
    )
    return np.column_stack([broad, env]).astype("f"), env.astype("f")


def cycles(x):
    # Rows correspond to true or zero-padded time positions. No circular wrap.
    n = x.shape[1]
    v = np.square(np.abs(rfft(x, n=2 * n, axis=1, workers=1)))
    corr = irfft(v, n=2 * n, axis=1, workers=1)[:, :105]
    corr = corr / np.maximum(1.0e-6, corr[:, :1])
    bands = []
    for lo, hi in [(12, 24), (24, 43), (43, 70), (70, 104)]:
        g = corr[:, lo:hi]
        bands.append(g.max(1))
    short = corr[:, 12:49]
    b = short.argmax(1) + 12
    u = np.take_along_axis(corr, (2 * b)[:, None, :], axis=1)[:, 0]
    best = short.max(1)
    pk = best + 0.68 * u
    width = np.mean(short >= np.maximum(0.1, 0.7 * best)[:, None, :], axis=1)
    return np.column_stack(
        [
            *bands,
            b / 100.0,
            u,
            pk,
            width,
            corr[:, 6:32].min(1),
            np.sqrt(np.maximum(0, (x * x).mean(1))),
        ]
    )


def extract(x):
    z, e = envelope(x)
    ticks = np.arange(max(1, len(x) // 8000 - 1)) * 50
    rows = []
    for i in range(0, len(ticks), 64):
        a = ticks[i : i + 64, None]
        t = a + np.arange(100)
        q = z[np.minimum(t, len(z) - 1)]
        hi = q.max(1)
        lo = q.min(1)
        delta = np.diff(q, axis=1)
        columns = [
            q.mean(1),
            hi,
            lo,
            q.std(1),
            np.abs(delta).mean(1),
            np.abs(q[:, :50].mean(1) - q[:, 50:].mean(1)),
            q[:, 25:75].std(1),
        ]
        for width in [100, 220]:
            ix = a + np.arange(-width, width + 100)
            valid = (ix >= 0) & (ix < len(e))
            r = e[np.clip(ix, 0, len(e) - 1)] * valid[:, :, None]
            columns.append(cycles(r))
        rows.append(np.column_stack(columns).astype("f"))
    return np.vstack(rows)


def make(p):
    out = CACHE / p / "rhythm23.npy"
    if not out.is_file():
        start = time.time()
        data = []
        for i, (_, x) in enumerate(waves(p)):
            data.append(extract(x))
            if i in (0, 4) or (i + 1) % 200 == 0:
                print(p, i + 1, round(time.time() - start, 2), flush=True)
        z = np.concatenate(data)
        if len(z) != len(boundaries(p)[0]) or not np.isfinite(z).all():
            raise ValueError("bad features")
        tmp = out.with_suffix(".part.npy")
        np.save(tmp, z)
        tmp.replace(out)
    return np.load(out, mmap_mode="r")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for p in ap.parse_args().parts:
        print("done", p, make(p).shape, time.strftime("%T"), flush=True)
