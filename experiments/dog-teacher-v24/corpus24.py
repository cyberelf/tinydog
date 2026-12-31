"""An offline subset of the Canine Age Transition Vocalization Dataset.
Read each archive member in memory. No video, transcript or class field is a model input.
"""

import csv
import io
import json
import tarfile
from collections import Counter

import numpy as np
import soundfile as sf
from assets24 import RES, STORE, checked
from learning import save


def manifest():
    rec = {}
    units = 0
    with checked("metadata").open() as f:
        for x in csv.DictReader(f, delimiter="\t"):
            units += 1
            if x["has_barkseq_audio"] != "1":
                continue
            name = x["barkseq_audio"]
            r = rec.setdefault(
                name,
                dict(
                    dog=x["dog_id"],
                    video=x["video_id"],
                    duration=float(x["barkseq_duration_seconds"]),
                    count=0,
                ),
            )
            if r["dog"] != x["dog_id"] or r["video"] != x["video_id"]:
                raise ValueError("multiple sources")
            r["count"] += 1
    if len(rec) != 55369 or units != 79142:
        raise ValueError("unexpected release")
    return rec


def selection(rec):
    # Only sequences long enough for reliable overlap screening. Limit source dominance.
    ok = [k for k, r in rec.items() if 0.98 <= r["duration"] <= 7.0]
    rng = np.random.default_rng(2417)
    order = rng.permutation(len(ok))
    dog = Counter()
    video = Counter()
    keys = set()
    for i in order:
        k = ok[i]
        r = rec[k]
        if dog[r["dog"]] >= 120 or video[r["video"]] >= 2:
            continue
        keys.add(k)
        video[r["video"]] += 1
        dog[r["dog"]] += 1
    return keys


def build():
    allmeta = manifest()
    chosen = selection(allmeta)
    print("screen candidates", len(chosen), flush=True)
    out = []
    formats = Counter()
    temp = STORE / "short24.part.bin"
    with tarfile.open(checked("sequences"), "r|") as tar, temp.open("wb") as raw:
        for member in tar:
            name = member.name.removeprefix("./")
            if name not in chosen:
                continue
            if not member.isfile() or member.size >= 2_000_000:
                raise ValueError("bad audio member")
            src = io.BytesIO(tar.extractfile(member).read())
            data = sf.info(src)
            src.seek(0)
            x, sr = sf.read(src, dtype="float32", always_2d=True)
            key = f"{sr}_{x.shape[1]}_{data.subtype}"
            formats[key] += 1
            if sr != 16000 or x.shape[1] != 1 or not np.isfinite(x).all():
                raise ValueError((sr, x.shape))
            info = allmeta[name]
            if abs(len(x) / sr - info["duration"]) > 0.002:
                raise ValueError("duration mismatch")
            out.append(dict(name=name, **info, offset=raw.tell() // 4, n=len(x)))
            x.tofile(raw)
            if len(out) % 1000 == 0:
                print("read", len(out), flush=True)
    if len(out) != len(chosen) or len(set(r["name"] for r in out)) != len(chosen):
        raise ValueError("missing member")
    temp.replace(STORE / "short24.bin")
    save(out, STORE / "short24.json")
    meta = dict(
        total_sequences=len(allmeta),
        total_dogs=len({r["dog"] for r in allmeta.values()}),
        selected=len(out),
        dogs=len({r["dog"] for r in out}),
        videos=len({r["video"] for r in out}),
        samples=sum(x["n"] for x in out),
        formats=dict(formats),
    )
    save(meta, RES / "selection24.json")
    print(meta, flush=True)


def inputs():
    rows = json.loads((STORE / "short24.json").read_text())
    f = np.memmap(STORE / "short24.bin", dtype="f", mode="r")
    if sum(r["n"] for r in rows) != len(f):
        raise ValueError("wrong PCM size")
    return rows, f


def wave(row, x):
    return x[row["offset"] : row["offset"] + row["n"]]


if __name__ == "__main__":
    build()
