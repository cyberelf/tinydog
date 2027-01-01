"""Select a small shuffled listening set from screened training windows. Keep the key private."""

import json

import numpy as np
from archive71 import STORE
from cache11 import CACHE, index
from pool71 import selected
from scipy.ndimage import maximum_filter1d
from screen71 import PART


def sample():
    if len(selected()) != 51:
        raise ValueError("training source")
    with np.load(STORE / "evidence71.npz") as q:
        d = {k: q[k] for k in q.files}
    f = index(PART)["files"]
    n = np.array([max(1, 1 + (r[1] - 16000) // 8000) for r in f])
    g = np.repeat(np.arange(len(n)), n)
    t = np.arange(len(g)) - (n.cumsum() - n)[g]

    def load(k):
        return np.load(CACHE / PART / (k + ".npy"))

    yam = load("yam")
    h = np.maximum(load("atst")[:, 18], load("passt")[:, 18])
    risk = (yam[:, 132:277].max(1) > 0.012) | (yam[:, 24:35].max(1) > 0.04) | (h > -4.5)
    legal = d["use"] & ~maximum_filter1d(risk, 11) & (t >= 4) & (t < n[g] - 4)
    lo = (d["score"] < 0) & (d["peak"] < 0)
    hi = (d["score"] >= 0) & (d["peak"] >= 0)
    long = d["poly"] & ~d["medium"]
    level = d["score"] + d["peak"]
    rows = []
    for desc, target, order, count in [
        ("long_weak", long & lo, level, 4),
        ("outside", ~d["poly"] & hi, -level, 3),
        ("poly_only", d["poly"] & ~d["mono"], level, 2),
        ("long_strong", long & hi, -level, 3),
    ]:
        ids = np.flatnonzero(legal & target)
        print(desc, len(ids), flush=True)
        done = 0
        for i in ids[np.argsort(order[ids], kind="stable")]:
            if any(r["i"] == g[i] for r in rows):
                continue
            rows.append(
                dict(
                    part=PART,
                    i=int(g[i]),
                    at=float(0.5 * t[i] - 2),
                    case=desc,
                    window=int(i),
                )
            )
            done += 1
            if done == count:
                break
    np.random.default_rng(7171).shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = sample()
    (STORE / "review_key.json").write_text(json.dumps(rows))
    print("selected", len(rows), flush=True)
