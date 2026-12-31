"""The original test manifests and 1-second crop policy are immutable."""

import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
CLASSES = ["chihuahua", "gsd", "husky", "pitbull", "shibainu"]


def read(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def wave(p):
    a, sr = sf.read(p, dtype="float32")
    assert a.ndim == 1 and sr == 16000 and len(a)
    return a


def center(a):
    if len(a) < 16000:
        l = (16000 - len(a)) // 2
        return np.pad(a, (l, 16000 - len(a) - l))
    e = np.r_[0.0, np.cumsum(a * a, dtype=np.float64)]
    i = np.argmax(e[16000:] - e[:-16000])
    return a[i : i + 16000]


def sample(r):
    a = wave(r["path"])
    i = int(r["offset"])
    if i < 0:
        return center(a)
    segment = a[i : i + 16000]
    return np.pad(segment, (0, 16000 - len(segment)))


def filters(bands):
    edges = 700 * np.expm1(
        np.linspace(np.log1p(60 / 700), np.log1p(7800 / 700), bands + 2)
    )
    bins = np.arange(257)[:, None] * 16000 / 512
    return np.maximum(
        0,
        np.minimum(
            (bins - edges[:-2]) / np.diff(edges)[:-1],
            (edges[2:] - bins) / np.diff(edges)[1:],
        ),
    ).astype("f")


MEL = filters(64)
HANN = np.hanning(512).astype("f")


def powers(w):
    frames = (
        np.lib.stride_tricks.sliding_window_view(w, 512, axis=-1)[:, ::320, :] * HANN
    )
    return abs(rfft(frames, axis=-1)) ** 2


def feat(w):
    mel = powers(w) @ MEL
    return 10 * np.log10(np.maximum(mel, 1.0e-10))


def transform(x, mode):
    peak = x.max((1, 2), keepdims=True)
    if mode == "mel":
        return np.clip((x - peak) / 35 + 1.0, -1.0, 1.0)
    if mode == "level":
        return np.clip((x - (0.55 * peak + 9.0)) / 38.0 + 1.0, -1.0, 1.0)
    if mode == "volume":
        return np.clip((x - 22.0) / 42.0 + 1.0, -1.0, 1.0)
    if mode == "local":
        per = x.max(2, keepdims=True)
        return np.clip(1.0 + (x - np.maximum(peak - 22.0, per)) / 28.0, -1.0, 1.0)
    if mode == "clean":
        noise = x.mean(axis=1, keepdims=True)
        return np.clip((x - peak + 35.0) / 52.0 + (x - noise) / 47.0, -1.0, 1.0)
    if mode == "edge":
        return np.clip(
            (x - peak + 35.0) / 66.0 + (x - x.mean(axis=2, keepdims=True)) / 30.0,
            -1.0,
            1.0,
        )
    if mode == "focus":
        # Compress low-energy gaps. Use the same observed window at inference.
        high = (x.max(2, keepdims=True) > peak - 26.0).astype("f")
        return np.clip((x - peak) / 29.0 + 1.0, -1.0, 1.0) * high
    if mode == "norm":
        return np.clip(
            (x - x.mean((1, 2), keepdims=True))
            / (2.5 + 2.0 * x.std((1, 2), keepdims=True)),
            -1.0,
            1.0,
        )
    if mode == "flank":
        high = x.max(2, keepdims=True) > peak - 32
        return (
            np.clip(
                0.2
                + (x - np.maximum(peak - 23.0, x.max(2, keepdims=True))) / 35.0
                + (x - x.mean(axis=2, keepdims=True)) / 44.0,
                -1.0,
                1.0,
            )
            * high
        )
    raise ValueError(mode)


def make(rows, target):
    feats = []
    for j in range(0, len(rows), 80):
        feats.append(feat(np.stack([sample(r) for r in rows[j : j + 80]])))
    X = np.concatenate(feats)
    print(target, X.shape, Counter(r["split"] for r in rows), flush=True)
    np.savez(
        target + ".npz",
        x=X,
        group=[r["group"] for r in rows],
        b=[int(r["breed"]) for r in rows],
        y=[int(r["dog"]) for r in rows],
        fold=[int(r["split"]) for r in rows],
        paths=[r["path"] for r in rows],
        start=[int(r["offset"]) for r in rows],
    )


def extra():
    # Exclude new recordings that duplicate either an older file or another new one.
    from scipy.spatial import cKDTree

    base = read("sources.csv")
    new = read("more.csv")
    base = [r for r in base if r["path"].endswith(".wav")]
    rows = base + new
    skip = set()
    seen = {}
    sig = []
    ids = []
    for j, r in enumerate(rows):
        a = wave(r["path"])
        h = hashlib.sha256(a.tobytes()).digest()
        if h in seen:
            if j >= len(base):
                skip.add(j)
            continue
        seen[h] = j
        if len(a) < 4096:
            continue
        chunks = np.lib.stride_tricks.sliding_window_view(a, 4096)[::1024]
        power = np.mean(chunks**2, axis=1)
        for _ in range(5):
            t = int(power.argmax())
            if power[t] < 1e-8:
                break
            z = np.sqrt((chunks[t].reshape(16, -1) ** 2).mean(1))
            sig.append(z / np.linalg.norm(z))
            ids.append((j, t * 1024))
            power[max(t - 3, 0) : t + 4] = 0
    for i, j in cKDTree(sig).query_pairs(0.07):
        a, p = ids[i]
        b, q = ids[j]
        if a == b or b < len(base) or b in skip:
            continue
        u = wave(rows[a]["path"])[p : p + 4096]
        v = wave(rows[b]["path"])[q : q + 4096]
        if abs(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)) >= 0.985:
            skip.add(b)
            if a >= len(base) and rows[a]["group"] != rows[b]["group"]:
                skip.add(a)
    kept = []
    for j, r in enumerate(new, len(base)):
        if j not in skip:
            k = CLASSES.index(Path(r["path"]).name.split("_")[1])
            kept.append(dict(r, breed=k, offset=-1, dog=1))
    with (R / "more_windows.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader()
        w.writerows(kept)
    print("removed", len(skip))
    make(kept, "extra")


def timing(rows):
    events = defaultdict(list)
    for path in Path(".").glob("*_audios_tsv/*.tsv"):
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                events[r["filename"]].append((float(r["onset"]), float(r["offset"])))
    labels = []
    for r in rows:
        active = np.zeros(100, dtype="f")
        for t1, t2 in events[Path(r["path"]).name]:
            sec = int(r["offset"]) / 16000
            i = max(0, int(np.floor((t1 - sec) * 100)))
            j = min(100, int(np.ceil((t2 - sec) * 100)))
            if j > i:
                active[i:j] = 1.0
        assert int(active.any()) == int(r["dog"])
        labels.append(active)
    np.save("timing.npy", labels)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "extra":
        extra()
    else:
        rows = [
            r
            for r in read("windows.csv")
            if (int(r["breed"]) >= 0) == (task == "breed")
        ]
        if task != "breed":
            timing(rows)
        make(rows, task)
