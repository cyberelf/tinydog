"""Screen unlabelled waveforms. Exclude linked dogs from further training.
Only private workspace files retain source indices. No label file is opened here.
"""

import time
from collections import Counter

import numpy as np
import support14
from assets24 import RES, STORE
from corpus24 import inputs, wave
from learning import save
from marks14 import BITS, SEED, WIDTH, WINDOW, landmarks
from shared14 import audio, load, shortlist, verify


def query(rows, x):
    desc = []
    starts = []
    ids = []
    for j, row in enumerate(rows):
        pos, keys = landmarks(wave(row, x))
        desc.append(keys.astype("f2"))
        starts.append(pos)
        ids.append(np.full(len(pos), j))
    vec = np.vstack(desc)
    proj = np.random.default_rng(SEED).standard_normal((WIDTH, BITS), dtype="f")
    code = []
    for i in range(0, len(vec), 2048):
        q = vec[i : i + 2048].astype("f") @ proj
        code.append(np.packbits(q >= 0, axis=1).copy().view("<u2"))
    return dict(
        x=vec,
        code=np.vstack(code),
        id=np.concatenate(ids),
        t=np.concatenate(starts),
        source=np.full(len(vec), "young24", dtype="U8"),
    )


def check():
    rows, x = inputs()
    q = query(rows, x)

    def get(pair):
        k, j = pair
        if k == "young24":
            return np.pad(wave(rows[j], x).astype("d"), (WINDOW, WINDOW))
        return audio(pair)

    # The V14 verifier uses this accessor only for the aligned time-domain samples.
    support14.audio = get
    parts = [
        "valid",
        "test",
        "strong",
        "supplement",
        "cal",
        "fresh",
        "weak",
        "public",
        "external",
        "animaldev",
        "animal",
        "extra",
        "room",
        "domestic",
        "background",
        "synthetic",
        "play",
    ]
    fit = {
        "strong",
        "room",
        "animal",
        "extra",
        "supplement",
        "domestic",
        "background",
        "synthetic",
        "play",
    }
    links = []
    for i in range(0, len(parts), 4):
        section = parts[i : i + 4]
        other = load(section)
        candidates = shortlist(q, other, False, 0.84)
        print("retrieved", section, len(candidates), time.strftime("%T"), flush=True)
        for (pair, _), (score, t, u) in candidates.items():
            a, b = pair
            trial = verify(get(a), get(b), t, u)
            if trial is None:
                continue
            info = dict(a=a, b=b, **trial)
            detail = support14.confirm(info)
            if detail["broad"] or abs(info["ncc"]) >= 0.90:
                links.append(dict(a=a, b=b, shape=float(score), **trial, **detail))
        print("linked total", len(links), flush=True)
    save(links, STORE / "links24.json")
    # Remove the entire anonymized dog for development or evaluation overlaps;
    # prevent repeated source videos in the remaining training material.
    bad_dogs = {rows[z["a"][1]]["dog"] for z in links if z["b"][0] not in fit}
    bad_videos = {rows[z["a"][1]]["video"] for z in links}
    use = np.array(
        [r["dog"] not in bad_dogs and r["video"] not in bad_videos for r in rows]
    )
    np.save(STORE / "screen24.npy", use)
    group = Counter(z["b"][0] for z in links)
    summary = dict(
        compared=parts,
        attempted=len(rows),
        linked_sequences=len({z["a"][1] for z in links}),
        verified_offsets=dict(sorted(group.items())),
        excluded_dogs=len(bad_dogs),
        linked_videos=len(bad_videos),
        kept_dogs=len({r["dog"] for r, k in zip(rows, use, strict=True) if k}),
        kept=int(use.sum()),
    )
    save(summary, RES / "screen24.json")
    print(summary, flush=True)


if __name__ == "__main__":
    check()
