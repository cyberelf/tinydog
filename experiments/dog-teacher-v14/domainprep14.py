"""Prepare training recordings without inspecting historical or reserve labels.
Only audio fingerprints are read from the other partitions. No time label is
assigned to a weak positive, even if the model is very confident.
"""

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from animalprep import records
from audio4 import sig
from cache11 import CACHE, waves
from distractors12 import blocked
from domainlabel14 import listing
from learning import save
from prepare11 import write_pcm
from targets import wins

from domain14 import RELEASES, RES, sha

ROOT = Path("domain14")
OTHER = (
    "room",
    "extra",
    "cal",
    "weak",
    "fresh",
    "strong",
    "test",
    "valid",
    "animal",
    "animaldev",
    "public",
    "external",
    "supplement",
    "background",
)


def fingerprint(x):
    pcm = (np.clip(x, -1.0, 1.0) * 32767).round().astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def previous():
    f = ROOT / "known.json"
    stamp = {p: sha(CACHE / p / "manifest.json") for p in OTHER}
    if f.exists():
        meta = json.loads(f.read_text())
        if meta["manifests"] == stamp:
            return set(meta["known"])
    old = set()
    for p in OTHER:
        old.update(fingerprint(x) for _, x in waves(p))
        print("checked audio", p, len(old), flush=True)
    save(dict(manifests=stamp, known=sorted(old)), f)
    return old


def selection():
    data = defaultdict(list)
    for r in listing("synthetic21_train/soundscapes.tsv"):
        lo, hi = float(r["onset"]), float(r["offset"])
        if not 0 <= lo < hi <= 10.001:
            raise ValueError("invalid synthetic event")
        data[r["filename"]].append((lo, hi, r["event_label"]))
    dogs = {k for k, row in data.items() if any(t == "Dog" for _, _, t in row)}
    cats = {k for k, row in data.items() if any(t == "Cat" for _, _, t in row)} - dogs

    def take(keys, n):
        return set(
            sorted(
                keys, key=lambda k: hashlib.sha256(("onset14/" + k).encode()).digest()
            )[:n]
        )

    sel = dogs | take(cats, 540) | take(data.keys() - dogs - cats, 460)
    print("training metadata", len(data), len(dogs), len(cats), len(sel), flush=True)
    return {k: data[k] for k in sorted(sel)}


def synthetic():
    name, size, h = RELEASES["desedsynth"]
    f = Path(name)
    if f.stat().st_size != size or sha(f) != h:
        raise ValueError("bad soundscapes archive")
    wanted = selection()
    old = previous()
    if (ROOT / "domestic_hashes.json").is_file():
        old.update(json.loads((ROOT / "domestic_hashes.json").read_text()))
    seen = set()
    meta = []
    used = set()
    digest = hashlib.sha256()
    reject = Counter()

    def read():
        with tarfile.open(f, mode="r|gz") as tf:
            for m in tf:
                path = Path(m.name)
                k = path.name
                if not m.isfile() or k not in wanted:
                    continue
                if (
                    k in seen
                    or m.size > 1024**2
                    or path.parts[-3:-1] != ("synthetic21_train", "soundscapes_16k")
                ):
                    raise ValueError("unrecognized entry")
                seen.add(k)
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                if sr != 16000 or x.shape != (160000,) or not np.isfinite(x).all():
                    raise ValueError("synthetic format")
                fp = fingerprint(x)
                if fp in old or fp in used:
                    reject["identical_pcm"] += 1
                    continue
                if np.max(abs(x)) < 1e-4:
                    reject["silence"] += 1
                    continue
                used.add(fp)
                ref = records("synthetic/" + k, len(x), wanted[k])
                meta.append(ref)
                digest.update((k + sig(x)).encode())
                yield k, x

    write_pcm("synthetic", read())
    if seen != wanted.keys():
        raise ValueError("incomplete archive")
    save(meta, CACHE / "synthetic" / "supervision.json")
    save(sorted(used), ROOT / "synthetic_hashes.json")
    summary = dict(
        training_only=True,
        requested=len(wanted),
        files=len(meta),
        excluded=dict(reject),
        positive_files=sum(bool(r["broad"]) for r in meta),
        cat_files=sum(bool(r["cat"]) for r in meta),
        windows=19 * len(meta),
        positive_windows=int(sum(wins(r["broad"], 160000).sum() for r in meta)),
        ordered_audio=digest.hexdigest(),
        archive=h,
    )
    save(summary, RES / "synthetic14.json")
    print(summary, flush=True)


def domestic():
    src = ROOT / "pool.json"
    pool = json.loads(src.read_text())
    deny = blocked() | set(json.loads(Path("background12/pool.json").read_text()))
    if pool.keys() & deny:
        raise ValueError("held-out source")
    old = previous()
    if (ROOT / "synthetic_hashes.json").exists():
        old.update(json.loads((ROOT / "synthetic_hashes.json").read_text()))
    used = set()
    meta = []
    reject = Counter()
    digest = hashlib.sha256()

    def read():
        for v, r in sorted(pool.items()):
            if v != r["video"] or r["partition"] != "unbalanced":
                raise ValueError("bad id")
            f = ROOT / "flac" / (v + ".flac")
            if not f.with_suffix(".json").exists():
                reject["audio_unavailable"] += 1
                continue
            m = json.loads(f.with_suffix(".json").read_text())
            if sha(f) != m["hash"]:
                raise ValueError("bad hash")
            x, sr = sf.read(f, dtype="float32")
            if sr != 16000 or x.shape != (m["n"],) or not np.isfinite(x).all():
                raise ValueError("format")
            fp = fingerprint(x)
            if fp in old or fp in used:
                reject["identical_pcm"] += 1
                continue
            used.add(fp)
            weak = [k.capitalize() for k in ("cat", "dog") if r[k]]
            meta.append(dict(weak=weak, source=v))
            digest.update((v + sig(x)).encode())
            yield r["filename"], x

    write_pcm("domestic", read())
    save(meta, CACHE / "domestic" / "supervision.json")
    save(sorted(used), ROOT / "domestic_hashes.json")
    summary = dict(
        training_only=True,
        pool_hash=sha(src),
        requested=len(pool),
        files=len(meta),
        excluded=dict(reject),
        positive_files=sum("Dog" in r["weak"] for r in meta),
        cat_files=sum("Cat" in r["weak"] for r in meta),
        ordered_audio=digest.hexdigest(),
    )
    save(summary, RES / "domestic14.json")
    print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "parts", nargs="+", choices=["previous", "synthetic", "domestic", "selection"]
    )
    args = ap.parse_args()
    for k in args.parts:
        globals()[k]()
