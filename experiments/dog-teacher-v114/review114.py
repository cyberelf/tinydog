"""Private listening panels for mistakes on animals and outdoor sounds."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from cache11 import CACHE, waves

from animals114 import animal_tags, choose


def panel():
    part = "animals"
    skip = set(json.loads(Path("screen114.json").read_text())["removed"][part])
    spans = json.loads((CACHE / part / "cascade114.json").read_text())["segments"][
        "isolated"
    ]
    tags = animal_tags()
    rng = np.random.default_rng(11431)
    hits, extra = [], []
    for i, ((key, _, dog, _, _), ev) in enumerate(zip(choose(), spans, strict=True)):
        if i in skip or not ev or set(tags[key]) & {"Music", "Speech", "Human_voice"}:
            continue
        a, b = max(ev, key=lambda t: t[1] - t[0])
        (hits if dog else extra).append([i, round((a + b) * 8000), dog])
    rng.shuffle(hits)
    cases = extra + hits[: len(extra)]
    rng.shuffle(cases)
    dst = Path("review114")
    dst.mkdir(exist_ok=True)
    write_panel(dst, part, cases)
    (dst / "key.json").write_text(json.dumps(cases))


def outdoor():
    """One trigger per field recording, balanced with time-aligned detections."""
    from pool71 import DOG, labels

    from fetch114 import pools

    removed = json.loads(Path("screen114.json").read_text())["removed"]
    p, m = labels()
    rng = np.random.default_rng(11446)
    picks = {}
    for part in ("event", "background"):
        spans = json.loads((CACHE / part / "cascade114.json").read_text())["segments"]
        items = []
        for i, (k, v, w) in enumerate(
            zip(pools()[part], spans["raw"], spans["isolated"], strict=True)
        ):
            if i in removed[part]:
                continue
            eligible = []
            for a, b in [*v, *w]:
                mid = (a + b) * 0.5
                if any(
                    label in ("Music", "Voices") and a0 < mid + 1.5 and b0 > mid - 1.5
                    for label, a0, b0 in p[k] + m[k]
                ):
                    continue
                if part == "event" and not any(
                    label == DOG and a0 <= mid < b0 for label, a0, b0 in p[k]
                ):
                    continue
                eligible.append((a, b))
            if eligible:
                a, b = max(eligible, key=lambda x: x[1] - x[0])
                items.append([i, round((a + b) * 8000), part])
        picks[part] = items
    rng.shuffle(picks["event"])
    n = len(picks["background"])
    if n == 0 or len(picks["event"]) < n:
        raise ValueError("unbalanced panel")
    cases = picks["background"] + picks["event"][:n]
    rng.shuffle(cases)
    dst = Path("outdoor114")
    dst.mkdir(exist_ok=True)
    for part in picks:
        write_panel(dst, part, cases)
    (dst / "key.json").write_text(json.dumps(cases))
    print("Outdoor excerpts", len(cases))


def write_panel(dst, part, cases):
    for i, (_, w) in enumerate(waves(part)):
        for j, (k, t, source) in enumerate(cases):
            if k == i and (part == "animals" or part == source):
                x = np.zeros(48000, "f")
                a, b = max(0, t - 24000), min(len(w), t + 24000)
                x[a - t + 24000 : b - t + 24000] = w[a:b]
                x *= 0.85 / max(1e-6, np.max(np.abs(x)))
                sf.write(dst / f"{j:02d}.wav", x, 16000, subtype="PCM_16")


if __name__ == "__main__":
    panel()
    outdoor()
