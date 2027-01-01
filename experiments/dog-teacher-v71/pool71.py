"""Use both published DataSED tables to select non-musical, dog-containing soundscapes."""

import csv
import hashlib
import io
import time
from collections import defaultdict

import numpy as np
import soundfile as sf
from archive71 import STORE, directory, extract
from scipy.signal import resample_poly

DOG = "Dog barkings and howlings"
SHA = (
    "7426f43c5f641b817cbaf0b9098e03c4c73486bc4f1978eee840ead3303af5c0",
    "e2ad145c76ff5a00b413ee61e38e3fb7d5f6a8e8f7563056d6e4445865a5f879",
)


def labels():
    records = []
    for t, h in zip(("Polyphonic", "Monophonic"), SHA, strict=True):
        f = STORE / (t + "_sound_detection.csv")
        if hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise ValueError(t)
        d = defaultdict(list)
        with f.open(encoding="utf-8") as b:
            for r in csv.DictReader(b):
                name = r["sound_name"]
                start, end = map(float, [r["start_time"], r["end_time"]])
                d[name].append((r["class_name"], start, end))
        records.append(d)
    return records


def selected():
    p, m = labels()

    def song(k):
        return any(c == "Music" for c, *_ in p[k] + m[k])

    names = sorted(
        k
        for k in p.keys() & m.keys()
        if any(c == DOG for c, *_ in p[k]) and not song(k)
    )
    if len(names) != 51:
        raise ValueError("metadata")
    return names


def file(k):
    return STORE / (k + ".npy")


def groups(rows, keys):
    data = []
    for k in keys:
        if data and rows[data[-1]][1] != rows[k][0].header_offset:
            yield data
            data = []
        data.append(k)
    if data:
        yield data


def download():
    rows = directory()
    keys = selected()
    todo = [k for k in keys if not file(k).exists()]
    for group in groups(rows, todo):
        for k, buf in extract(rows, group):
            x, sr = sf.read(io.BytesIO(buf), always_2d=True, dtype="float32")
            if not np.isfinite(x).all() or sr != 44100 or len(x) < sr:
                raise ValueError("audio")
            v = resample_poly(x.mean(1), 160, 441).astype("f")
            path = file(k)
            with path.with_suffix(".partial").open("wb") as dest:
                np.save(dest, v, allow_pickle=False)
            path.with_suffix(".partial").replace(path)
            print(
                keys.index(k) + 1,
                len(keys),
                sr,
                len(v),
                time.strftime("%T"),
                flush=True,
            )
    print(
        "seconds",
        sum(len(np.load(file(k), mmap_mode="r")) for k in keys) / 16000.0,
        flush=True,
    )


if __name__ == "__main__":
    download()
