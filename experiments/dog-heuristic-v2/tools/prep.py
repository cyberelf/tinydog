"""Prepare PCM, with no evaluation labels. Training augmentation uses train sources exclusively."""

import csv
import io
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from audio4 import (
    CHUNK,
    HOP,
    SR,
    R,
    chunks,
    digest,
    loadjson,
    norm,
    rms,
    sig,
    signal,
)
from newdata import dst

BARK = {"train": "5", "valid": "6", "test": "-1"}


def rows(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def anno(part, tags=("dog", "dog_noise", "Dog")):
    src = (
        next(z for z in rows("sources.csv") if z["path"].endswith("/" + part + ".tsv"))
        if part in BARK
        else None
    )
    if src:
        assert digest(src["path"]) == src["sha256"]
        text = Path(src["path"]).read_text()
    else:
        name = (
            "validation/validation.tsv"
            if part == "fresh"
            else "train/audioset_strong.tsv"
        )
        with tarfile.open(dst("meta")) as f:
            key = next(n for n in f.getnames() if n.endswith("/metadata/" + name))
            text = f.extractfile(key).read().decode("utf-8-sig")
    events = defaultdict(list)
    for z in csv.DictReader(io.StringIO(text), delimiter="\t"):
        k = z["event_label"]
        if k in tags:
            events[z["filename"]].append((float(z["onset"]), float(z["offset"])))
    return events


def coverage(ev, t):
    mask = np.zeros(100, dtype=np.uint8)
    end = t + 1
    dur = 0.0
    prev = t
    for a, b in sorted(ev):
        left = max(t, a, prev)
        right = min(end, b)
        if left >= right:
            continue
        dur += right - left
        prev = right
        mask[
            max(0, int(np.floor(100 * (left - t) + 1.0e-6))) : min(
                100, int(np.ceil(100 * (right - t) - 1.0e-6))
            )
        ] = 1
    if dur > 0 and not mask.any():
        mask[0] = 1
    return dur, mask


def home(mode):
    with tarfile.open(dst(mode), "r|gz") as tar:
        for m in tar:
            if m.name.endswith(".wav") and "/._" not in m.name:
                yield Path(m.name).name, signal(io.BytesIO(tar.extractfile(m).read()))


MEMORY = {}


class Store:
    def __init__(self, part):
        self.part = part
        self.items = []
        self.frames = []
        self.paths = []
        self.group = []
        self.source = []
        self.lengths = []
        self.f = io.BytesIO() if part in MEMORY else Path(part + ".raw").open("wb")  # noqa: SIM115 - closed at finish

    def add(self, name, group, w, events=None, source=None):
        for chunk, start, slots, length in chunks(w):
            j = len(self.paths)
            self.f.write(chunk.astype("<f", copy=False).tobytes())
            self.paths.append(name)
            self.group.append(group)
            self.source.append(source or name)
            self.lengths.append(length)
            for k in slots:
                sample = (start + int(k)) * HOP
                self.items.append((j, k, sample))
                if events is not None:
                    _, tags = coverage(events, sample / SR)
                    self.frames.append(tags)

    def finish(self):
        part = self.part
        if part in MEMORY:
            MEMORY[part] = np.frombuffer(self.f.getvalue(), dtype="<f").reshape(
                -1, CHUNK
            )
        size = self.f.tell()
        self.f.close()
        assert len(self.frames) in (0, len(self.items))
        assert size == len(self.paths) * CHUNK * 4
        np.savez(
            part + ".npz",
            ix=np.array(self.items, dtype="i"),
            paths=np.array(self.paths),
            group=np.array(self.group),
            source=np.array(self.source),
            lengths=np.array(self.lengths),
            frames=np.array(self.frames, dtype="u1"),
        )
        print(
            "prepared",
            part,
            len(set(self.paths)),
            len(self.paths),
            len(self.items),
            flush=True,
        )


def bark(part):
    entries = [
        r
        for r in rows("sources.csv")
        if r["split"] == BARK[part] and r["path"].endswith(".wav")
    ]
    events = anno(part) if part == "train" else None
    out = Store(part)
    for z in entries:
        p = z["path"]
        assert digest(p) == z["sha256"]
        out.add(
            p,
            z["group"],
            signal(p),
            events[Path(p).name] if events is not None else None,
        )
    out.finish()


def domestic(mode):
    parts = ["room", "cal", "extra"] if mode == "real" else ["fresh"]
    dest = {k: Store(k) for k in parts}
    targets = {a["path"]: a for a in rows("partitions.csv") if a["split"] in parts}
    if mode == "real":
        events = anno("room")
        targets.update(
            {
                x["path"]: dict(x, split="extra", video=x["path"][1:12])
                for x in loadjson(R / "extra_sources.json")
            }
        )
    for name, w in home(mode):
        if name not in targets:
            continue
        a = targets.pop(name)
        assert sig(w) == a["sha256"]
        k = a["split"]
        if k == "extra":
            # A fixed, source-level subset of the unused DCASE training negatives.
            if int(a["sha256"][:8], 16) % 3:
                continue
            assert not events[name]
        dest[k].add(
            name, a["video"], w, events[name] if k in ("room", "extra") else None
        )
    assert not targets
    for m in dest.values():
        m.finish()


def metadata(part):
    with np.load(part + ".npz") as d:
        return dict(d)


def pcm(part):
    if part in MEMORY:
        return MEMORY[part]
    return np.memmap(part + ".raw", dtype="<f", mode="r").reshape(-1, CHUNK)


def augment():
    rng = np.random.default_rng(4759)
    tr = metadata("train")
    rm = metadata("room")
    w = pcm("train")
    h = pcm("room")
    lab = anno("train")
    keep = anno("room")
    pool = [
        i
        for i, a in enumerate(rm["paths"])
        if not keep[a] and rm["lengths"][i] >= 8 * SR
    ]
    fg = [j for j, a in enumerate(tr["paths"]) if lab[Path(a).name]]
    # Retain the true positions when changing gain and mixing. Include unusual negatives.
    alt = Store("gain")
    blend = Store("mix")
    starts = {int(r[0]): int(r[2] - r[1] * HOP) for r in tr["ix"]}
    for i in rng.choice(len(w), size=650, replace=False):
        name = tr["paths"][i]
        off = starts[i] / SR
        ev = [(a - off, b - off) for a, b in lab[Path(name).name]]
        x = w[i, : tr["lengths"][i]]
        alt.add(f"gain{i}", tr["group"][i], norm(x), ev, name)
    alt.finish()
    for j in range(760):
        i = rng.choice(fg)
        b = rng.choice(pool)
        name = tr["paths"][i]
        off = starts[i] / SR
        x = w[i, : tr["lengths"][i]]
        start = rng.integers(0, 1 + (CHUNK - len(x)) // 160) * 160
        ev = [
            (max(a - off, 0) + start / SR, min(b0 - off, len(x) / SR) + start / SR)
            for a, b0 in lab[Path(name).name]
            if a - off < len(x) / SR and b0 > off
        ]
        gain = 10 ** (rng.choice([-12, -6, 0, 6, 12]) / 20)
        mix = h[b].copy()
        mix[start : start + len(x)] += (
            x * gain * max(0.001, rms(h[b])) / max(0.0001, rms(x))
        )
        mix = norm(mix) if j % 2 == 0 else mix / max(1.0, abs(mix).max())
        blend.add(f"mix{j}", tr["group"][i], mix, ev, name + "|" + rm["paths"][b])
    blend.finish()
    cats = Store("cats")
    with zipfile.ZipFile(dst("cat")) as z:
        files = sorted(n for n in z.namelist() if n.lower().endswith(".wav"))
        for j, n in enumerate(files):
            a = signal(io.BytesIO(z.read(n)))[:CHUNK]
            i = rng.choice(pool)
            x = h[i].copy()
            start = rng.integers(CHUNK - len(a) + 1)
            x[start : start + len(a)] += (
                a
                * 10 ** (rng.choice([0, 6, 12]) / 20)
                * max(0.001, rms(x))
                / max(0.0001, rms(a))
            )
            cats.add(f"cat{j}", rm["group"][i], norm(x), [], n + "|" + rm["paths"][i])
    cats.finish()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k in BARK:
            bark(k)
        elif k == "augment":
            augment()
        elif k in ("real", "fresh"):
            domestic(k)
        else:
            raise ValueError(k)
