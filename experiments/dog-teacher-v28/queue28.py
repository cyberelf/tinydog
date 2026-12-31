"""Queue development recordings for listening. Private files never enter a fit."""

import csv
from pathlib import Path

import numpy as np
from agreement28 import FAMILIES, ROOT, reference, single, subsets
from cache11 import index
from compare_labels import get
from fit12 import load
from learn13 import refs
from learning import save


def queue(p):
    ok, y, g, st, _masks = subsets(p)
    votes = [
        (np.stack([single(p, x) for x in names]).clip(-5, 5).mean(0) >= 0)
        for names in FAMILIES[p].values()
    ]
    base = reference(p) >= 0
    hit = (base != y) & ok & np.all(np.stack(votes) != y, axis=0)
    files = index(p)["files"]
    sources = refs(p)
    yam = load(p, "yam")
    music = (load(p, "atst")[:, 18] + load(p, "passt")[:, 18]) / 2.0
    music_risk = np.maximum.reduceat(
        (yam[:, 132:277].max(1) > 0.012)
        | (yam[:, 24:33].max(1) > 0.04)
        | (music > -4.0),
        st,
    )
    tags = get([q[0] for q in files]) if p == "cal" else {}
    history = set()
    for version, what in [
        (12, "dev_review12.csv"),
        (13, "inspections13.csv"),
        (14, "audit14.csv"),
        (20, "audit20.csv"),
    ]:
        f = ROOT.parent / ("dog-teacher-v" + str(version)) / what
        if not f.is_file():
            f = ROOT.parent / ("v" + str(version)) / what
        if f.is_file():
            with f.open() as stream:
                for r in list(csv.reader(stream))[1:]:
                    if r[0] == p:
                        history.add(int(r[1]))
    ids = np.unique(g[hit])
    out = []
    for i in ids:
        path, n, _, _ = files[i]
        music_tag = any(
            any(
                term in t.lower()
                for term in [
                    "music",
                    "singing",
                    "instrument",
                    "song",
                    "guitar",
                    "piano",
                    "melody",
                    "rap",
                    "drum",
                    "flute",
                    "orchestra",
                    "humming",
                ]
            )
            for _, _, t in tags.get(path, [])
        )
        if music_tag or music_risk[i]:
            continue
        focus = hit & (g == i)
        loc = (np.flatnonzero(focus) - st[i]) / 2.0
        row = {
            "part": p,
            "i": int(i),
            "duration": round(n / 16000, 3),
            "examined": i in history,
            "miss": [float(u) for u, v in zip(loc, y[focus], strict=True) if v],
            "false": [float(u) for u, v in zip(loc, y[focus], strict=True) if not v],
            "segments": sources[i]["broad"],
        }
        out.append(row)
    print(p, len(ids), len(out), len([v for v in out if not v["examined"]]), flush=True)
    return out


if __name__ == "__main__":
    a = queue("cal") + queue("valid")
    rng = np.random.default_rng(2819)
    rng.shuffle(a)
    save(a, Path("private28.json"))
    for i, v in enumerate(a):
        if not v["examined"]:
            print(i, v["part"], v["duration"])
