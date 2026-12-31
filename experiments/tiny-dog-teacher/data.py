"""Barkopedia. Preserve the edge model's file split and all window boundaries."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SPLITS = {"train": "5", "valid": "6", "test": "-1"}


def read(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def write(name, a):
    (R / name).write_text(json.dumps(a, indent=2, allow_nan=False) + "\n")


def rows(split):
    return [r for r in read("windows.csv") if r["split"] == SPLITS[split]]


def signal(path):
    a, sr = sf.read(path, dtype="float32")
    assert sr == 16000 and a.ndim == 1
    return a


def load(split, field):
    return np.load(split + "_" + field + ".npy", mmap_mode="r")


def prepare(split):
    files = [r for r in read("sources.csv") if r["split"] == SPLITS[split]]
    labels = next(
        r for r in read("sources.csv") if r["path"].endswith("/" + split + ".tsv")
    )
    events = defaultdict(list)
    for r in files + [labels]:
        assert hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"]
    with open(labels["path"]) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            assert r["event_label"] in ("dog", "dog_noise")
            events[r["filename"]].append((float(r["onset"]), float(r["offset"])))
    rlist = rows(split)
    pcm = np.lib.format.open_memmap(
        split + "_pcm.npy", mode="w+", dtype="float32", shape=(len(rlist), 16000)
    )
    truth = np.zeros((len(rlist), 100), "f")
    count = 0
    for item in files:
        p = item["path"]
        w = signal(p)
        for t in range(0, max(1, len(w) - 15999), 8000):
            r = rlist[count]
            assert (p, t, item["group"]) == (r["path"], int(r["offset"]), r["group"])
            part = w[t : t + 16000]
            pcm[count] = np.pad(part, (0, 16000 - len(part)))
            # Overlap at 10 ms resolution, with a positive label for any non-empty intersection.
            for a, b in events[Path(p).name]:
                lo = max(0, int(np.floor((a - t / 16000) * 100)))
                hi = min(100, int(np.ceil((b - t / 16000) * 100)))
                if hi > lo:
                    truth[count, lo:hi] = 1
            assert int(truth[count].any()) == int(r["dog"])
            count += 1
    assert count == len(rlist)
    pcm.flush()
    np.save(split + "_time.npy", truth)
    print(split, len(files), count, int(truth.max(1).sum()), flush=True)


def mel(n, lo, hi):
    hz = 700 * np.expm1(np.linspace(np.log1p(lo / 700), np.log1p(hi / 700), n + 2))
    bins = np.arange(257)[:, None] * 16000 / 512
    return np.maximum(
        0,
        np.minimum(
            (bins - hz[:-2]) / np.diff(hz)[:-1], (hz[2:] - bins) / np.diff(hz)[1:]
        ),
    ).astype("f")


FILTER = mel(80, 50, 7850)


def frontend(w):
    # Center 100 frames inside one second without borrowing sound from its neighbors.
    f = np.lib.stride_tricks.sliding_window_view(
        np.pad(w, ((0, 0), (120, 120))), 400, axis=1
    )[:, ::160, :]
    s = np.abs(rfft(f * np.hanning(400).astype("f"), n=512)) ** 2
    return 10 * np.log10(np.maximum(s @ FILTER, 1.0e-10))


def extract(split):
    a = load(split, "pcm")
    out = []
    for j in range(0, len(a), 64):
        out.append(frontend(a[j : j + 64]))
    x = np.concatenate(out)
    np.save(split + "_mel.npy", x)
    print(split, x.shape, flush=True)


def verify_groups():
    u = {}
    for r in read("windows.csv"):
        assert u.setdefault(r["group"], r["split"]) == r["split"]
    assert len(u) == 304


if __name__ == "__main__":
    verify_groups()
    for split in sys.argv[1:]:
        prepare(split)
        extract(split)
