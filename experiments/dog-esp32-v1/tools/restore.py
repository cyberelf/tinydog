"""Restore the historical signals without scoring or consulting time labels."""

import csv
import ctypes
import hashlib
import io
import os
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from prepare import WORK as T
from scipy.signal import resample_poly

local = Path(os.environ["P"]).parent
source = local / "dog-teacher-v6/results"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(x):
    w, sr = sf.read(io.BytesIO(x), always_2d=True, dtype="float32")
    w = w.mean(1)
    return w if sr == 16000 else resample_poly(w, 16000, sr)


def signals(p):
    if p == "fresh":
        want = {
            a["path"]: a["sha256"]
            for a in csv.DictReader((source / "partitions.csv").open())
            if a["split"] == "fresh"
        }
        with tarfile.open(T / "fresh.tar.gz", "r|gz") as tar:
            for f in tar:
                name = Path(f.name).name
                if not f.isfile() or name not in want:
                    continue
                w = read(tar.extractfile(f).read())
                assert digest(w.astype("<f4").tobytes()) == want.pop(name)
                yield name, w
        assert not want
    else:
        for a in csv.DictReader((source / "sources.csv").open()):
            if a["split"] != "-1":
                continue
            path = Path(a["path"])
            assert not path.is_absolute() and ".." not in path.parts
            b = (T / path).read_bytes()
            assert digest(b) == a["sha256"]
            yield path.name, read(b)


def restore(p):
    lib = ctypes.CDLL(str(T / "mel.so"))
    lib.extract.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    with np.load(local / f"dog-cascade-v1/results/{p}_scores.npz") as a:
        paths = a["paths"]
        idx = np.flatnonzero(a["offsets"] == 0)
        groups = np.unique(a["groups"], return_inverse=True)[1]
    order = {Path(s).name: i for i, s in enumerate(paths[idx])}
    assert len(order) == len(idx)
    ids = np.repeat(np.arange(len(idx)), np.diff(np.r_[idx, len(paths)]))
    sizes = np.zeros(len(idx), dtype=int)
    feat = np.lib.format.open_memmap(
        T / f"{p}.npy", mode="w+", dtype="i1", shape=(len(paths), 96, 64)
    )
    for name, w in signals(p):
        i = order.pop(name)
        sizes[i] = len(w)
        if len(w) < 16000:
            w = np.pad(w, (0, 16000 - len(w)))
        raw = np.clip(np.rint(w * 32768), -32768, 32767).astype("<i2")
        assert max(1, len(raw) // 8000 - 1) == (ids == i).sum()
        assert (
            lib.extract(raw.ctypes.data, len(raw), feat[idx[i]].ctypes.data)
            == (ids == i).sum()
        )
    assert not order
    feat.flush()
    np.savez(T / f"{p}_layout.npz", ids=ids, groups=groups, lens=sizes)
    print(p, len(idx), len(ids), len(np.unique(groups)), flush=True)


if __name__ == "__main__":
    for p in ("test", "fresh"):
        restore(p)
