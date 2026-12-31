"""Source-level split and audio checks for additional strong training supervision."""

import hashlib
import json
from collections import Counter

import numpy as np
import soundfile as sf
from animaldata import CAT, DOG, LOCAL, population
from cache11 import index
from frames import CACHE
from prep import rows, sig
from prepare11 import ROOT, write_pcm
from targets import union, wins


def held(video):
    # Fixed before audio modeling. Only training sources may be considered.
    return (
        int(hashlib.sha256(("tinydog-animals-" + video).encode()).hexdigest(), 16) % 5
        == 0
    )


def read(video):
    path = LOCAL / "flac" / (video + ".flac")
    meta = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["hash"]:
        raise ValueError("audio digest")
    y, sr = sf.read(path, dtype="float32")
    assert sr == 16000 and y.ndim == 1 and len(y) == meta["n"]
    return y


def previous():
    from audio4 import R

    known = {r["sha256"] for f in ["sources.csv", "partitions.csv"] for r in rows(f)}
    known.update(
        row["sha256"] for row in json.loads((R / "extra_sources.json").read_text())
    )
    weak = index("weak")
    pcm = np.memmap(CACHE / "weak" / "pcm.bin", mode="r", dtype="f").reshape(-1, 160000)
    assert len(pcm) == len(weak["files"])
    for w, f in zip(pcm, weak["files"], strict=True):
        known.add(sig(w[: f[1]]))
    return known


def records(video, n, ev):
    def group(tags):
        return union([(max(0.0, a), min(n / 16000, b)) for a, b, t in ev if t in tags])

    return dict(
        original=group({"Dog"}),
        broad=group(DOG),
        cat=group(CAT - {"Hiss"}),
        animal=group({"Animal", "Domestic animals, pets"}),
        speech=group(
            {
                "Speech",
                "Male speech, man speaking",
                "Female speech, woman speaking",
                "Child speech, kid speaking",
            }
        ),
        pant=group({"Pant (dog)", "Pant"}),
        bark=group({"Bark", "Yip", "Bow-wow"}),
        rough=group({"Howl", "Growling", "Whimper (dog)"}),
        weak=[],
        source=video,
    )


def prepare():
    old = previous()
    eligible = json.loads((LOCAL / "eligible.json").read_text())
    pool = population()
    external = json.loads((CACHE / "public" / "sources.json").read_text())
    blocked = {r["video"] for r in external}
    old.update(r["digest"] for r in external)
    used = set()
    assert set(eligible).issubset(pool)
    audit = {
        "requested": len(eligible),
        "held_out_video": 0,
        "identical_pcm": 0,
        "quality_removed": 0,
        "no_visible_event": 0,
    }
    for part in ["animal", "animaldev"]:
        meta = []
        windows = 0
        labels = 0
        summary = Counter()

        def source():
            nonlocal windows, labels
            for v in sorted(eligible):
                if held(v) != (part == "animaldev"):
                    continue
                if v in blocked:
                    audit["held_out_video"] += 1
                    continue
                if not (LOCAL / "flac" / (v + ".json")).is_file():
                    audit["quality_removed"] += 1
                    continue
                x = read(v)
                h = sig(x)
                if h in old or h in used:
                    audit["identical_pcm"] += 1
                    continue
                row = records(v, len(x), pool[v]["events"])
                if eligible[v]["dog"] and not row["broad"]:
                    audit["no_visible_event"] += 1
                    continue
                assert v not in used
                used.update([h, v])
                m = wins(row["broad"], len(x))
                windows += len(m)
                labels += int(m.sum())
                for k in [
                    "original",
                    "broad",
                    "cat",
                    "bark",
                    "rough",
                    "pant",
                    "speech",
                ]:
                    summary[k] += int(bool(row[k]))
                meta.append(row)
                yield pool[v]["clip"] + ".flac", x

        write_pcm(part, source())
        (CACHE / part / "supervision.json").write_text(json.dumps(meta))
        audit[part] = dict(
            files=len(meta),
            positive_windows=labels,
            windows=windows,
            classes=dict(summary),
        )
    assert audit["requested"] == sum(
        v if type(v) == int else v["files"]
        for k, v in audit.items()
        if k != "requested"
    )
    print(audit)
    (ROOT / "results" / "animal_inputs.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )


if __name__ == "__main__":
    prepare()
