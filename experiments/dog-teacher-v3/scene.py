"""Build training and new held-out partitions by video. Never opens validation annotations."""

import csv
import hashlib
import io
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from blind import signal, windows
from data import ROOT, read, write
from newdata import dst

TAGS = ["Dog", "Cat", "Speech"]


def video(p):
    assert p.startswith("Y") and p[12] == "_", p
    return p[1:12]


def labels(which):
    with tarfile.open(dst("meta")) as f:
        member = next(n for n in f.getnames() if n.endswith("/metadata/" + which))
        text = f.extractfile(member).read().decode("utf-8-sig")
    e = defaultdict(list)
    for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
        if not r["event_label"] and not r["onset"] and not r["offset"]:
            # An explicit file-only row denotes a recording with no annotated event.
            e.setdefault(r["filename"], [])
            continue
        e[r["filename"]].append(
            (float(r["onset"]), float(r["offset"]), r["event_label"])
        )
    return e


def targets(events, t):
    out = np.zeros((3, 100), np.uint8)
    for a, b, k in events:
        if k in TAGS and a < t + 1 and b > t:
            lo = max(0, int(np.floor(100 * (a - t) + 1.0e-6)))
            hi = min(100, int(np.ceil(100 * (b - t) - 1.0e-6)))
            if hi > lo:
                out[TAGS.index(k), lo:hi] = 1
    return out


def waveform_id(w):
    return hashlib.sha256(w.astype("<f4", copy=False).tobytes()).hexdigest()


def stream(key):
    with tarfile.open(dst(key), "r|gz") as tar:
        for m in tar:
            if m.name.endswith(".wav") and "/._" not in m.name:
                yield Path(m.name).name, signal(io.BytesIO(tar.extractfile(m).read()))


def seed(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:10], 16)


class Writer:
    def __init__(self, key):
        self.key = key
        self.f = open(key + ".raw", "wb")  # noqa: SIM115 - finish() closes the stream before mapping it
        self.names = []
        self.offset = []
        self.y = []

    def add(self, p, w, events=None, truth=None):
        for t, x in windows(w):
            self.names.append(p)
            self.offset.append(t)
            self.f.write(x.astype("f", copy=False).tobytes())
            if events is not None:
                self.y.append(targets(events, t / 16000))
            if truth is not None:
                self.y.append(truth[:, t // 160 : t // 160 + 100])

    def finish(self):
        self.f.close()
        n = len(self.names)
        key = self.key
        raw = Path(key + ".raw")
        pcm = np.memmap(raw, dtype="float32", mode="r", shape=(n, 16000))
        np.save(key + "_pcm.npy", pcm)
        del pcm
        raw.unlink()
        np.save(key + "_paths.npy", self.names)
        np.save(key + "_offset.npy", self.offset)
        info = {"files": len(set(self.names)), "windows": n}
        if self.y:
            y = np.stack(self.y)
            assert y.shape == (n, 3, 100)
            np.save(key + "_tags.npy", y)
            tag = y.max(2).astype(bool)
            info.update({name: int(t.sum()) for name, t in zip(TAGS, tag.T)})
            info["both"] = int((tag[:, 0] & tag[:, 2]).sum())
        write(key + "_audit.json", info)
        print(key, info, flush=True)


def prepare():
    vids = {r["path"].split("+")[1] for r in read("sources.csv") if "+" in r["path"]}
    vids.update(p[:11] for p in np.load(ROOT / "v2/desed_raw.npz")["paths"])
    raw = labels("train/audioset_strong.tsv")
    a, b, c = [Writer(k) for k in ["room", "cal", "fresh"]]
    manifest = []
    seen = set()
    hashes = set()
    skips = Counter()
    for mode in ["real", "fresh"]:
        for p, w in stream(mode):
            v = video(p)
            sig = waveform_id(w)
            if v in vids or sig in hashes or (mode == "fresh" and v in seen):
                skips[mode + "_overlap"] += 1
                continue
            if mode == "real":
                assert p in raw, p
                tags = {k for _, _, k in raw[p]}
                if seed("cal3" + v) % 6 == 0:
                    dest = b
                elif "Dog" in tags or "Cat" in tags or seed("bg3" + v) % 7 == 0:
                    dest = a
                else:
                    skips["unused_training_source"] += 1
                    continue
                seen.add(v)
            else:
                dest = c
            hashes.add(sig)
            manifest.append({"path": p, "video": v, "split": dest.key, "sha256": sig})
            dest.add(p, w, raw[p] if mode == "real" else None)
        if mode == "real":
            a.finish()
            b.finish()
        else:
            c.finish()
    with (ROOT / "results/partitions.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=manifest[0].keys())
        wr.writeheader()
        wr.writerows(manifest)
    write("removed.json", skips)
    print(skips, flush=True)


if __name__ == "__main__":
    prepare()
