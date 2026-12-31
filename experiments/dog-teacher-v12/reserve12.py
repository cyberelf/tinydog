"""Prepare the new evaluation split before training concludes. No reference rows are read."""

import hashlib
import json
from collections import Counter

import soundfile as sf
from animalprep import previous
from audio4 import sig
from cache11 import CACHE, waves
from fit12 import RES
from independent12 import DIRECTORY
from prepare11 import write_pcm


def reserve():
    data = DIRECTORY / "eval_slices.json"
    summary = json.loads((RES / "external_selection.json").read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest() != summary["manifest_sha256"]:
        raise ValueError("selection fingerprint")
    candidates = json.loads(data.read_text())
    old = previous()
    old.update(
        r["digest"] for r in json.loads((CACHE / "public" / "sources.json").read_text())
    )
    for part in ("animal", "animaldev", "supplement"):
        for _, w in waves(part):
            old.add(sig(w))
    stat = Counter()
    used = set()
    provenance = []

    def source():
        for v, r in sorted(candidates.items()):
            a = DIRECTORY / "flac" / (v + ".flac")
            j = a.with_suffix(".json")
            if not j.exists():
                stat["unavailable"] += 1
                continue
            meta = json.loads(j.read_text())
            if hashlib.sha256(a.read_bytes()).hexdigest() != meta["hash"]:
                raise ValueError("digest mismatch")
            x, sr = sf.read(a, dtype="float32")
            if x.ndim != 1 or sr != 16000 or len(x) != meta["n"]:
                raise ValueError("inconsistent waveform")
            h = sig(x)
            if h in old or h in used:
                stat["duplicate_pcm"] += 1
                continue
            used.add(h)
            provenance.append(dict(video=v, digest=h))
            stat["files"] += 1
            stat["samples"] += len(x)
            stat["windows"] += max(1, len(x) // 8000 - 1)
            yield r["clip"] + ".flac", x

    write_pcm("external", source())
    assert (
        stat["files"] + stat["duplicate_pcm"] + stat["unavailable"]
        == summary["retained"]
    )
    q = CACHE / "external" / "sources.json"
    q.write_text(json.dumps(provenance))
    result = dict(
        counts=stat,
        reference_free=True,
        source_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),
    )
    print(result, flush=True)
    (RES / "external_reservation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    reserve()
