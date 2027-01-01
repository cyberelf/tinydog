"""Assemble a shuffled review list from *training* audio, never development or test."""

import json
from pathlib import Path

import numpy as np
from cache11 import index
from fit12 import load
from learning import save
from partial26 import WEAK, data, outputs
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
SEED = 5609


def ready():
    if WEAK != "domestic":
        raise ValueError("training only")
    _g, st, ok, dog = data()
    r = index(WEAK)["files"]
    pool = json.loads(Path("domain14/training_weak.json").read_text())
    tags = [set(pool[k]["tags"]) for k, *_ in r]
    music = set(range(137, 283)) | set(range(27, 38))
    exclude = np.array([bool(music & u) for u in tags])
    yam = load(WEAK, "yam")
    if yam.shape[1] != 521:
        raise ValueError("model classes")
    t = np.maximum(load(WEAK, "atst")[:, 18], load(WEAK, "passt")[:, 18])
    risk = (yam[:, 132:277].max(1) > 0.012) | (yam[:, 24:35].max(1) > 0.04) | (t > -4.5)
    ok = ok & ~exclude & ~np.maximum.reduceat(risk, st)
    z = outputs()
    prob = expit(z.mean(1))
    peak = np.maximum.reduceat(z.mean(1), st)
    # Start with files where whole-clip annotations and teacher detection differ.
    # Also include uncertain timings plus random lower-risk control recordings.
    score = np.add.reduceat((4 * prob * (1 - prob)) + expit(z).std(1), st)
    return ok, dog, peak, score, r


def queue():
    ok, dog, peak, score, r = ready()
    rng = np.random.default_rng(SEED)
    selected = []

    def draw(which, mask, n, order):
        ids = np.flatnonzero(ok & mask)
        ids = ids[~np.isin(ids, [row["i"] for row in selected])]
        ids = ids[np.argsort(order[ids], kind="stable")[:n]]
        print(which, len(ids), flush=True)
        for i in ids:
            selected.append(
                {
                    "part": WEAK,
                    "i": int(i),
                    "duration": r[i][1] / 16000,
                    "bucket": which,
                }
            )

    draw("miss", dog & (peak < 0), 48, peak)
    draw("extra", ~dog & (peak >= 0), 48, -peak)
    draw("uncertain", dog, 48, -score)
    draw("near", ~dog, 24, -peak)
    draw("control", dog, 24, rng.random(len(ok)))
    rng.shuffle(selected)
    if len({r["i"] for r in selected}) != len(selected):
        raise ValueError("repeat")
    return selected


if __name__ == "__main__":
    items = queue()
    save(items, Path("private56.json"))
    print("total", len(items), flush=True)
