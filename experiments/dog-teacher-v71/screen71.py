"""Check complete new soundscapes against each other and every existing evaluation source."""

import json
import time
from collections import Counter

import numpy as np
from archive71 import RES, STORE
from cache11 import CACHE, index, waves
from fit12 import boundaries
from learning import save
from pool71 import DOG, file, labels, selected
from prepare11 import write_pcm
from shared14 import audio, load, shortlist, verify
from support14 import confirm
from targets import wins

PART = "field71"
EVAL = ["valid", "cal", "weak", "animaldev", "fresh", "test", "public", "external"]
TRAIN = [
    "room",
    "strong",
    "animal",
    "extra",
    "background",
    "supplement",
    "play",
    "synthetic",
    "domestic",
    "mix24",
    "species62",
]


def prepare(keys):
    if not (CACHE / PART / "manifest.json").exists():
        write_pcm(
            PART,
            (
                (f"sound{i}.wav", np.load(file(k), allow_pickle=False))
                for i, k in enumerate(keys)
            ),
        )
    for k, (_, a) in zip(keys, waves(PART), strict=True):
        if not np.array_equal(a, np.load(file(k), allow_pickle=False)):
            raise ValueError("PCM")


def links():
    q = load([PART])
    found = []
    for parts in ([PART], EVAL[:4], EVAL[4:], TRAIN[:4], TRAIN[4:8], TRAIN[8:]):
        other = q if parts == [PART] else load(parts)
        rows = shortlist(q, other, other is q, 0.84)
        print(parts, len(rows), time.strftime("%T"), flush=True)
        for ((a, b), _), (_, t, u) in rows.items():
            trial = verify(audio(a), audio(b), t, u)
            if trial:
                row = dict(a=a, b=b, **trial)
                if abs(row["ncc"]) >= 0.9 or confirm(row)["broad"]:
                    found.append((a[1], b[0], b[1]))
        audio.cache_clear()
    return sorted(set(found))


def targets(keys, skip):
    m = index(PART)["files"]
    p, q = labels()
    fields = []
    timing = {}
    for group, desc in [(p, "poly"), (q, "mono")]:
        events = []
        count = clipped = 0
        for i, (k, (_, n, *_)) in enumerate(zip(keys, m, strict=True)):
            times = []
            for c, a, b in group[k]:
                if c != DOG:
                    continue
                if not (0 <= a < b):
                    raise ValueError("interval")
                if b > n / 16000:
                    clipped += 1
                if a < n / 16000:
                    times.append((a, min(b, n / 16000)))
            events.append(wins(times, n))
            if i not in skip:
                count += len(times)
        fields.append(np.concatenate(events))
        timing[desc] = dict(intervals=count, ends_past_file=clipped)
    g, st = boundaries(PART)
    use = ~np.isin(g, list(skip))
    poly, mono = fields
    if not (len(g) == len(poly) == len(mono)):
        raise ValueError("length")
    np.savez(STORE / "targets71.npz", poly=poly, mono=mono, use=use)
    return dict(
        usable=len(st) - len(skip),
        windows=int(use.sum()),
        seconds=sum(m[i][1] for i in range(len(keys)) if i not in skip) / 16000,
        poly=int((poly & use).sum()),
        mono=int((mono & use).sum()),
        poly_only=int((poly & ~mono & use).sum()),
        mono_only=int((mono & ~poly & use).sum()),
        timing=timing,
    )


def check():
    keys = selected()
    prepare(keys)
    matches = links()
    skip = {i for i, _, _ in matches}
    skip.update(j for _, p, j in matches if p == PART)
    stats = targets(keys, skip)
    (STORE / "links.json").write_text(json.dumps(matches))
    stats.update(
        selected=len(keys),
        removed=len(skip),
        links_by_source=dict(Counter(p for _, p, _ in matches)),
    )
    print(stats, flush=True)
    save(stats, RES / "source71.json")


if __name__ == "__main__":
    check()
