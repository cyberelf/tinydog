"""Prepare unlabeled audio only. The scoring step accesses the reference annotations separately."""

import hashlib
import io
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from data import load, read, write
from download_eval import MD5, TARGET


def signal(raw):
    x, sr = sf.read(raw, dtype="float32", always_2d=True)
    w = x.mean(1)
    return w if sr == 16000 else resample_poly(w, 16000, sr)


def windows(w):
    for i in range(0, max(1, len(w) - 15999), 8000):
        a = w[i : i + 16000]
        yield i, np.pad(a, (0, 16000 - len(a)))


def sources(split):
    if split == "clips":
        for path in sorted(Path("clips").glob("*.wav")):
            yield path.stem, signal(path)
    elif split == "desed":
        with TARGET.open("rb") as f:
            assert hashlib.file_digest(f, "md5").hexdigest() == MD5
        with tarfile.open(TARGET, "r|gz") as a:
            for m in a:
                if not m.name.endswith(".wav"):
                    continue
                assert m.name.startswith("audio/eval/public/")
                yield Path(m.name).name, signal(io.BytesIO(a.extractfile(m).read()))
    else:
        raise KeyError(split)


def ident(x):
    return hashlib.sha256(x.tobytes()).digest()


def prepare(split, prior):
    vids = {r["path"].split("+")[1] for r in read("sources.csv") if "+" in r["path"]}
    paths = []
    ts = []
    removed = {}
    seen = set()
    dups = 0
    lengths = Counter()
    with open(split + ".pcm", "wb") as f:
        for name, w in sources(split):
            lengths[len(w)] += 1
            if split == "desed" and any(k in name for k in vids):
                removed[name] = "Barkopedia source"
                continue
            sel = list(windows(w))
            if any(ident(x) in prior for t, x in sel if np.max(abs(x)) > 0.001):
                removed[name] = "exact active audio duplicate"
                continue
            key = ident(w)
            dups += int(key in seen)
            seen.add(key)
            for i, x in sel:
                paths.append(name)
                ts.append(i)
                f.write(x.tobytes())
    a = np.memmap(split + ".pcm", dtype="float32", mode="r", shape=(len(paths), 16000))
    np.save(split + "_pcm.npy", a)
    np.save(split + "_paths.npy", paths)
    np.save(split + "_offset.npy", ts)
    assert len(paths) == len(set(zip(paths, ts)))
    if split == "clips":
        assert len(paths) + len(removed) == 1035 and not any(ts)
    info = {
        "files": len(set(paths)),
        "windows": len(ts),
        "excluded": removed,
        "within_set_duplicates": dups,
        "lengths": lengths.most_common(10),
    }
    print(split, info, flush=True)
    write(split + "_audit.json", info)


if __name__ == "__main__":
    prior = {
        ident(x)
        for split in ["train", "valid", "test", "bg"]
        for x in load(split, "pcm")
    }
    for split in ["clips", "desed"]:
        prepare(split, prior)
