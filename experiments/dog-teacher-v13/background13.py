"""Validate the additional training waveforms and exclude duplicate audio or sources."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from animalprep import previous, records
from audio4 import sig
from cache11 import CACHE, waves
from distractors12 import DIR, blocked
from fit12 import RES as S12
from learning import save
from prepare11 import write_pcm
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
M = ROOT / "models"


def prepare():
    path = DIR / "pool.json"
    check = json.loads((S12 / "background_selection.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != check["sha256"]:
        raise ValueError("source manifest mismatch")
    data = json.loads(path.read_text())
    ids = blocked()
    assert not set(data) & ids
    old = previous()
    for p in ("public", "external"):
        old.update(
            r["digest"] for r in json.loads((CACHE / p / "sources.json").read_text())
        )
    for p in ("animal", "animaldev", "supplement"):
        old.update(sig(x) for f, x in waves(p))
    meta = []
    excluded = Counter()
    seen = set()
    tags = Counter()
    stats = Counter()

    def inputs():
        for video, row in sorted(data.items()):
            f = DIR / "flac" / (video + ".flac")
            if not f.with_suffix(".json").is_file():
                excluded["unavailable"] += 1
                continue
            md = json.loads(f.with_suffix(".json").read_text())
            if hashlib.sha256(f.read_bytes()).hexdigest() != md["hash"]:
                raise ValueError("corrupt waveform")
            x, sr = sf.read(f, dtype="float32")
            if (
                sr != 16000
                or x.ndim != 1
                or len(x) != md["n"]
                or not np.isfinite(x).all()
            ):
                raise ValueError("audio metadata")
            digest = sig(x)
            if digest in old or digest in seen:
                excluded["duplicate_pcm"] += 1
                continue
            ref = records(video, len(x), row["events"])
            if row["family"] == "canine" and not ref["broad"]:
                excluded["event_not_visible"] += 1
                continue
            if bool(ref["broad"]) != (row["family"] == "canine"):
                raise ValueError("unexpected label")
            seen.add(digest)
            meta.append(ref)
            ref["selection"] = row["family"]
            tags[row["family"]] += 1
            y = wins(ref["broad"], len(x))
            stats["positive_windows"] += int(y.sum())
            stats["windows"] += len(y)
            yield row["clip"] + ".flac", x

    write_pcm("background", inputs())
    (CACHE / "background" / "supervision.json").write_text(json.dumps(meta))
    assert len(meta) + sum(excluded.values()) == len(data)
    audit = dict(
        files=len(meta),
        excluded=excluded,
        classes=tags,
        windows=stats,
        training_only=True,
    )
    save(audit, RES / "background.json")
    print(audit, flush=True)


if __name__ == "__main__":
    prepare()
