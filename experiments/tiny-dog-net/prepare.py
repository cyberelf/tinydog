"""Run in the scratch directory after fetch.py. All test splits are fixed here."""

import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from fetch import BD, DS
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
BREEDS = ["chihuahua", "gsd", "husky", "pitbull", "shibainu"]
N = 16000


def wave(p):
    x, s = sf.read(p, dtype="float32")
    assert s == N and x.ndim == 1 and len(x)
    return x


def table(name, cols, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)


def group(p):
    if p.parts[0] == "dogspeak_released":
        return "dog_" + re.search("_dog_([0-9]+)", p.name).group(1)
    return p.name.split("+")[0]


def breed(p):
    return BREEDS.index("_".join(p.name.split("_")[1:-3]))


def dedup(paths):
    # Find exact PCM copies plus strongly correlated excerpts on a 1024-sample grid.
    exact = {}
    pairs = []
    fingerprints = []
    keys = []
    for p in paths:
        x = wave(p)
        key = hashlib.sha256(x.tobytes()).digest()
        if key in exact:
            pairs.append((exact[key], p, 1.0))
            continue
        exact[key] = p
        if len(x) < 4096:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(x, 4096)[::1024]
        # Select up to five loud, non-overlapping anchors per recording.
        power = (frames**2).mean(1)
        for _ in range(5):
            j = int(power.argmax())
            if power[j] < 1e-8:
                break
            f = frames[j].reshape(16, 256)
            z = np.sqrt((f * f).mean(1))
            fingerprints.append(z / np.linalg.norm(z))
            keys.append((p, j * 1024))
            power[max(j - 3, 0) : j + 4] = 0
    tree = cKDTree(fingerprints)
    seen = set()
    for a, b in sorted(tree.query_pairs(0.07)):
        p, i = keys[a]
        q, j = keys[b]
        if p == q or (p, q) in seen:
            continue
        x = wave(p)[i : i + 4096]
        y = wave(q)[j : j + 4096]
        corr = float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
        if abs(corr) >= 0.985:
            pairs.append((p, q, corr))
            seen.add((p, q))
    excluded = set()
    for p, q, _ in pairs:
        if group(p) == group(q):
            excluded.add(q)
        else:
            excluded.update([p, q])
    table("overlap.csv", "file_a file_b correlation", pairs)
    print("matches", len(pairs), "excluded", len(excluded))
    return excluded


def center(x):
    if len(x) < N:
        left = (N - len(x)) // 2
        return np.pad(x, (left, N - len(x) - left))
    # One fixed crop per DogSpeak recording, independent of predictions.
    eng = np.r_[0, np.cumsum(x * x, dtype=np.float64)]
    start = np.argmax(eng[N:] - eng[:-N])
    return x[start : start + N]


def filters():
    hz = 700 * (np.exp(np.linspace(np.log1p(80 / 700), np.log1p(7600 / 700), 34)) - 1)
    f = np.arange(257)[:, None] * N / 512
    return np.maximum(
        0, np.minimum((f - hz[:-2]) / np.diff(hz)[:-1], (hz[2:] - f) / np.diff(hz)[1:])
    ).astype("f")


MEL = filters()
WIN = np.hanning(400).astype("f")


def features(w):
    f = np.lib.stride_tricks.sliding_window_view(w, 400, axis=-1)[:, ::320, :] * WIN
    a = np.abs(np.fft.rfft(f, n=512, axis=-1)).astype("f") ** 2
    mel = a @ MEL
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    return np.maximum(-1.0, 1.0 + (db - db.max((1, 2), keepdims=True)) / 35.0).astype(
        "f"
    )


def main():
    files = sorted(Path("dogspeak_released").glob("*/*.wav"))
    bd = sorted(Path(".").glob("*_audios/*.wav"))
    meta = sorted(Path(".").glob("*_audios_tsv/*.tsv"))
    assert len(meta) == 3 and len(bd) == 1818 and len(files) > 2900
    paths = files + bd
    exclude = dedup(paths)
    # Five development folds and one permanently separate test split.
    rng = random.Random(20261230)
    folds = {}
    for k in range(5):
        ids = sorted({group(p) for p in files if breed(p) == k})
        rng.shuffle(ids)
        for j, g in enumerate(ids):
            assert g not in folds
            folds[g] = -1 if j % 5 == 0 else (j - j // 5 - 1) % 5
    assert len(folds) == 156
    events = defaultdict(list)
    channels = {}
    for p in meta:
        for r in csv.DictReader(p.open(), delimiter="\t"):
            assert r["event_label"] in ("dog", "dog_noise")
            events[r["filename"]].append(
                (float(r["onset"]), float(r["offset"]), r["event_label"])
            )
    assert set(events) <= set(p.name for p in bd)
    for p in bd:
        code = {"strong_audios": 5, "valid_audios": 6, "test_audios": -1}[p.parent.name]
        assert channels.setdefault(group(p), code) == code
        folds[group(p)] = code
    table(
        "sources.csv",
        "db path sha256 group split",
        [
            (
                DS if p in files else BD,
                str(p),
                hashlib.sha256(p.read_bytes()).hexdigest(),
                group(p) if p.suffix == ".wav" else "",
                ("excluded" if p in exclude else folds[group(p)])
                if p.suffix == ".wav"
                else "metadata",
            )
            for p in paths + meta
        ],
    )
    rows = []
    waves = []
    for p in paths:
        if p in exclude:
            continue
        x = wave(p)
        g = group(p)
        fold = folds[g]
        if g.startswith("dog_"):
            waves.append(center(x))
            rows.append((p, g, fold, breed(p), 1, -1, "breed"))
        else:
            # Fixed half-second hop. No use of annotations to choose test windows.
            for start in range(0, max(1, len(x) - N + 1), 8000):
                secs = start / N
                ov = [
                    label
                    for a, b, label in events[p.name]
                    if min(b, secs + 1) > max(a, secs)
                ]
                label = (
                    "dog_noise"
                    if "dog_noise" in ov
                    else ("dog" if ov else "background")
                )
                waves.append(np.pad(x[start : start + N], (0, max(0, N - len(x)))))
                rows.append((p, g, fold, -1, int(bool(ov)), start, label))
    table("windows.csv", "path group split breed dog offset tag", rows)
    print("counts", Counter((r[2], r[4]) for r in rows))
    X = np.concatenate(
        [features(np.stack(waves[j : j + 128])) for j in range(0, len(rows), 128)]
    )
    print(X.shape, X.min(), X.max(), np.isfinite(X).all())
    np.savez(
        "data.npz",
        x=X,
        group=[r[1] for r in rows],
        fold=[r[2] for r in rows],
        b=[r[3] for r in rows],
        y=[r[4] for r in rows],
        tag=[r[-1] for r in rows],
    )


if __name__ == "__main__":
    main()
