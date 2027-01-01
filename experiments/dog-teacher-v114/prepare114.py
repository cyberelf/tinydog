"""Anonymous waveform caches and acoustic overlap screening. Run outside the repo."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from cache11 import CACHE, waves
from events19 import sessions
from files19 import checked
from pool71 import file
from prepare11 import write_pcm
from scipy.signal import resample_poly
from shared14 import audio, load, shortlist, verify
from support14 import confirm

from fetch114 import pools

PARTS = ("event", "background", "play", "animals")
REF = ("valid", "strong")
DIGEST = "fc96f34400ee12e4f980f2012064cd6e27f0f27b7de632fcdec0ffe18d5cc901"


def digest(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def playback():
    # V19 order, but no annotation file is opened to prepare these recordings.
    with zipfile.ZipFile(checked("audio")) as z:
        lookup = {
            Path(k).name: k
            for k in z.namelist()
            if k.endswith(".wav")
            and not k.startswith("__")
            and not Path(k).name.startswith(".")
        }
        items = sessions()
        if set(lookup) != {k for k, _, _ in items}:
            raise ValueError("play session inventory")
        for name, _, seconds in items:
            path = lookup[name]
            if z.getinfo(path).file_size > 300 * 1024**2:
                raise ValueError("oversize")
            data, sr = sf.read(
                io.BytesIO(z.read(path)), dtype="float32", always_2d=True
            )
            if (
                sr != 48000
                or data.shape[1] not in (1, 2)
                or abs(len(data) / sr - seconds) > 1.01
            ):
                raise ValueError("play audio")
            yield resample_poly(data.mean(1), 1, 3).astype("<f4")


def source(part):
    if part == "play":
        yield from playback()
        return
    if part == "animals":
        from animals114 import ROOT, choose, directory, verify

        rows = directory()
        for name, *_ in choose():
            k = name + ".wav"
            buf = (ROOT / k).read_bytes()
            verify(buf, rows[k])
            x, sr = sf.read(io.BytesIO(buf), dtype="float32")
            common = math.gcd(sr, 16000)
            yield resample_poly(x, 16000 // common, sr // common).astype("<f4")
        return
    for name in pools()[part]:
        yield np.load(file(name), allow_pickle=False)


def prepare(part):
    base = CACHE / part
    if base.exists():
        raise FileExistsError(f"Use a fresh working directory for {part}")
    checks = []

    def items():
        for i, x in enumerate(source(part)):
            if x.ndim != 1 or x.dtype != "<f4" or not np.isfinite(x).all():
                raise ValueError("invalid waveform")
            checks.append(hashlib.sha256(x).hexdigest())
            yield f"clip{i:04d}", x

    write_pcm(part, items())
    if checks != [hashlib.sha256(w).hexdigest() for _, w in waves(part)]:
        raise ValueError("PCM alignment")
    checksum = hashlib.sha256("".join(checks).encode()).hexdigest()
    if part == "play" and checksum != DIGEST:
        raise ValueError("inconsistent with V19")
    (base / "waveform.sha256").write_text(checksum + "\n")


def scan(left, right):
    same = left == right
    a = load([left])
    b = a if same else load([right])
    hits = shortlist(a, b, same, 0.84)
    found = set()
    for ((p, q), _), (_, i, j) in hits.items():
        if (p[1], q[1]) in found:
            continue
        trial = verify(audio(p), audio(q), i, j)
        if trial and (
            abs(trial["ncc"]) >= 0.90 or confirm(dict(a=p, b=q, **trial))["broad"]
        ):
            found.add((p[1], q[1]))
    audio.cache_clear()
    print(left, right, len(hits), len(found), flush=True)
    return sorted(found)


def screen(parts):
    # Include all comparisons, even if an earlier comparison already removed a pair.
    parts = sorted(set(parts))
    skip = {p: set() for p in parts}
    results = {}
    hashes = {p: digest(CACHE / p / "pcm.bin") for p in parts + list(REF)}
    for i, p in enumerate(parts):
        for q in parts[i:] + list(REF):
            path = Path(f"link-{p}-{q}.json")
            tags = [hashes[p], hashes[q]]
            if path.exists():
                info = json.loads(path.read_text())
                if info["inputs"] != tags:
                    raise ValueError("stale overlap screen")
            else:
                info = {"inputs": tags, "matches": scan(p, q)}
                path.write_text(json.dumps(info))
            results[p + "/" + q] = len(info["matches"])
            for a, b in info["matches"]:
                skip[p].add(a)
                if q in skip:
                    skip[q].add(b)
    out = {"pairs": results, "removed": {p: sorted(v) for p, v in skip.items()}}
    print(out, flush=True)
    Path("screen114.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare", "screen"))
    cli.add_argument("parts", nargs="+", choices=PARTS)
    args = cli.parse_args()
    if args.action == "screen":
        screen(args.parts)
    else:
        for part in args.parts:
            prepare(part)
