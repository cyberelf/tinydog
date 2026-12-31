"""Find acoustically similar calls in the same recording without relying on timestamps.
A coherent match must stay similar over a sequence, including onset and decay.
"""

import argparse
import time
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from cache11 import CACHE, index
from cochlea14 import make
from tables11 import maps


def unit(x):
    v = x - x.mean(0, keepdims=True)
    return v / np.maximum(np.sqrt(np.sum(v * v, axis=1, keepdims=True)), 1e-5)


def average_diagonal(m, n):
    # A point and its reflected diagonal neighbours must agree.
    h = n // 2
    k = len(m)
    padded = np.pad(m, ((h, h), (h, h)), mode="edge")
    out = np.zeros_like(m)
    for i in range(n):
        out += padded[i : i + k, i : i + k]
    return out / n


def local_scores(t, cp):
    tags = t[:, :8]
    call = tags.max(1)
    cp_dog = cp[:, 0]
    short = tags[:, 1:4].max(1)
    rough = tags[:, 4:7].max(1)
    voice = t[:, 12:18].max(1)
    return np.column_stack(
        [call, cp_dog, short, rough, voice, t[:, 7], t[:, 10:12].max(1)]
    )


def sequence(spec, at, pa, tags, cp):
    # Do not centre features across recordings or normalize against a held-out set.
    n = len(spec)
    p = spec[:, 112:176].reshape(n, 2, 32).mean(1)
    contour = spec[:, :112].reshape(n, 4, 28).mean(1)[:, [0, 1, 2, 3, 4, 5, 6, 7]]
    flux = spec[:, 176:240].reshape(n, 2, 32).mean(1)
    delta = p - uniform_filter1d(p, 9, axis=0)
    acoustic = unit(np.column_stack([p, 1.4 * delta, flux, contour[:, :4]]))
    rep = unit(np.column_stack([unit(at[:, ::6]), unit(pa[:, 2::6])]))
    gram = average_diagonal(acoustic @ acoustic.T, 7)
    deep = average_diagonal(rep @ rep.T, 5)
    both = 0.54 * gram + 0.46 * deep
    z = local_scores(tags, cp)
    top = maximum_filter1d(z, 5, axis=0)
    idx = np.arange(n)
    gap = np.abs(idx[:, None] - idx)
    pieces = [z]
    for aff, delay in ((gram, 9), (deep, 12), (both, 22)):
        scores = np.where((gap >= delay) & (gap <= 320), aff, -20.0)
        pos = scores.argmax(1)
        best = np.maximum(scores[idx, pos], 0)
        active = (best > 0.0)[:, None]
        hit = np.where(active, top[pos], -10.0)
        partner = np.maximum((scores * 5.0 + top[:, 0][None, :]).max(1), -15.0)
        avg = np.maximum(scores, 0) ** 4
        votes = (avg @ z) / np.maximum(avg.sum(1, keepdims=True), 1.0e-8)
        votes = np.where(active, votes, -10.0)
        agreement = (z[:, 0] + partner) * 0.5
        near = idx[np.argmax(scores + 0.30 * top[:, 0][None, :], axis=1)]
        shared = np.where(active, np.minimum(top, top[near]), -10.0)
        pieces.extend(
            [
                best,
                hit[:, :5],
                partner,
                agreement,
                votes[:, :3],
                shared[:, :4],
                hit[:, 0] - z[:, 0],
            ]
        )
    return np.column_stack(pieces)


def compute(p):
    path = CACHE / p / "repeat18.npy"
    if path.is_file():
        return
    spec = make(p)
    at, pa, bt, asit, m2d, c1, c2, c3 = maps(
        p,
        ["atst", "passt", "asbeats", "asit", "m2d", "cp_atst", "cp_passt", "cp_beats"],
    )
    data = np.zeros((len(spec), 55), "f2")
    t = time.time()
    for j, (_, _, a, b) in enumerate(index(p)["files"]):
        for left in range(a, b, 350):
            right = min(left + 350, b)
            l = max(a, left - 320)
            r = min(b, right + 320)
            s = slice(l, r)
            tags = np.mean(
                [at[s, 768:], pa[s, 768:], bt[s, :20], asit[s, :20], m2d[s, :20]],
                0,
                dtype="f",
            )
            cp = np.mean([c1[s, :3], c2[s, :3], c3[s, :3]], 0, dtype="f")
            out = sequence(
                spec[s].astype("f"),
                at[s, :768].astype("f"),
                pa[s, :768].astype("f"),
                tags,
                cp,
            )
            data[left:right] = out[left - l : right - l]
        if (j + 1) % 300 == 0:
            print(p, j + 1, round(time.time() - t, 1), flush=True)
    if not np.isfinite(data).all():
        raise ValueError("invalid similarities")
    np.save(path, data)
    print("done", p, data.shape, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for p in ap.parse_args().parts:
        compute(p)
