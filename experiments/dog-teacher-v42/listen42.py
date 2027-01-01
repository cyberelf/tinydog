"""Local review queue for whole-recording misses and repeated excess detections."""

import csv
from pathlib import Path

import numpy as np
from cache11 import index
from clean14 import usable
from compare_labels import get
from diagnose42 import RES, predictions, segments, version
from fit12 import boundaries, load
from learn13 import refs, truth
from learning import save
from review37 import MUSIC


def inspect(p):
    files = index(p)["files"]
    ids = np.flatnonzero(usable(p))
    y, g, z, models = predictions(p)
    ref = segments(y, g, z)
    if len(g) != len(ids):
        raise ValueError("source count")
    u = [any(v[i] for v in models.values()) for i in range(len(y))]
    all_rows = segments(y, g, u)
    group, st = boundaries(p)
    if not np.array_equal(truth(p)[usable(p)[group]], y):
        raise ValueError("grid")
    yam = load(p, "yam")
    music = (load(p, "atst")[:, 18] + load(p, "passt")[:, 18]) * 0.5
    risk = np.maximum.reduceat(
        (yam[:, 132:277].max(1) > 0.012)
        | (yam[:, 24:33].max(1) > 0.04)
        | (music > -4.0),
        st,
    )
    tags = get([q[0] for q in files]) if p == "cal" else {}
    labels = refs(p)
    prior = set()
    for v, k in [
        (12, "dev_review12.csv"),
        (13, "inspections13.csv"),
        (14, "audit14.csv"),
        (20, "audit20.csv"),
        (28, "audit28.csv"),
        (37, "audit37.csv"),
    ]:
        with (version(v).parent / k).open() as f:
            for r in list(csv.reader(f))[1:]:
                if r[0] == p:
                    prior.add(int(r[1]))
    queue = []
    detail = []
    for j, i in enumerate(ids):
        kind, tp, fp, fn = ref[j]
        if not (kind in ("missed", "wrong_time", "empty") or fp >= 5 or fn >= 5):
            continue
        name, n, _, _ = files[i]
        extra = [k.lower() for _, _, k in tags.get(name, [])] + [
            k.lower() for k in labels[i].get("weak", [])
        ]
        blocked = bool(risk[i]) or any(term in t for t in extra for term in MUSIC)
        detail.append(
            {
                "type": kind,
                "reviewed": i in prior,
                "blocked": blocked,
                "windows": len(g[j]),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "union_tp": all_rows[j][1],
                "union_fn": all_rows[j][3],
            }
        )
        if blocked:
            continue
        queue.append(
            {
                "part": p,
                "i": int(i),
                "duration": n / 16000,
                "kind": kind,
                "reviewed": i in prior,
                "events": labels[i]["broad"],
                "actual": [int(y[k]) for k in g[j]],
                "base": [int(z[k]) for k in g[j]],
                "union": [int(u[k]) for k in g[j]],
            }
        )
    return queue, detail


if __name__ == "__main__":
    a = []
    data = {}
    for p in ("valid", "cal"):
        q, d = inspect(p)
        a += q
        data[p] = d
        print(p, len(q), len(d), sum(not x["reviewed"] for x in q))
    np.random.default_rng(4211).shuffle(a)
    save(a, Path("private42.json"))
    save(data, RES / "screen42.json")
