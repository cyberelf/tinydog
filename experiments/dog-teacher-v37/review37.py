"""Build a local blind review queue. Do not use its contents in training."""

from pathlib import Path

import numpy as np
from bias36 import MODELS as BIAS
from cache11 import index
from clean14 import usable
from compare_labels import get
from damage34 import MODELS as GATE
from fit12 import boundaries, load
from learn13 import refs, truth
from learning import save

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MUSIC = (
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
    "choir",
    "violin",
)


def select(p):
    g, st = boundaries(p)
    weak = p == "weak"
    a = "weak_" if weak else ""
    ok = usable(p)
    files = index(p)["files"]

    def flags(pool, k):
        with np.load(
            pool / ("cal_" + ("bias36" if pool == BIAS else "damage34") + ".npz")
        ) as z:
            v = z[a + k]
            if not np.array_equal(np.isfinite(v), ok if weak else ok[g]):
                raise ValueError("mask")
            return v >= 0

    base = flags(GATE, "anchor")
    variants = [
        flags(GATE, k) for k in ["square_root", "duration", "duration_cost", "both"]
    ] + [flags(BIAS, k) for k in ["contrast_count", "duration_contrast"]]
    change = np.stack([z != base for z in variants]).any(0)
    y = truth(p, "dog" if weak else "broad")
    if weak:
        selected = ok & (change | (base != y))
    else:
        selected = ok & np.maximum.reduceat(change, st)
    tags = get([q[0] for q in files])
    yam = load(p, "yam")
    music = (load(p, "atst")[:, 18] + load(p, "passt")[:, 18]) * 0.5
    risk = np.maximum.reduceat(
        (yam[:, 132:277].max(1) > 0.012)
        | (yam[:, 24:33].max(1) > 0.04)
        | (music > -4.0),
        st,
    )
    out = []
    original = refs(p)
    for i in np.flatnonzero(selected):
        name, n, *_ = files[i]
        labels = [k.lower() for _, _, k in tags.get(name, [])] + [
            k.lower() for k in original[i].get("weak", [])
        ]
        if risk[i] or any(s in tag for s in MUSIC for tag in labels):
            continue
        z = i if weak else (g == i)
        row = {
            "part": p,
            "i": int(i),
            "time": n / 16000.0,
            "label": y[z].tolist(),
            "base": base[z].tolist(),
            "updated": [v[z].tolist() for v in variants],
            "segments": original[i].get("broad", []),
        }
        out.append(row)
    return out, {"candidate_files": int(selected.sum()), "queued": len(out)}


if __name__ == "__main__":
    queue = []
    tally = {}
    for p in ["cal", "weak"]:
        a, tally[p] = select(p)
        queue += a
    np.random.default_rng(3701).shuffle(queue)
    save(queue, Path("private37.json"))
    save(tally, RES / "screen37.json")
    print(tally, flush=True)
