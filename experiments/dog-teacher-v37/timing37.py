"""Estimate whether acoustic evidence precedes or follows the reference.
The offset and pooling width are selected only on training recordings.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from compare21 import describe
from fit12 import boundaries
from learn13 import truth
from learning import save
from record16 import Record
from record24 import add
from sklearn.metrics import average_precision_score
from tables11 import maps
from uncertainty19 import run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TRAIN = {"b37": ["strong"], "w37": ["room", "animal", "extra"]}
VIEWS = ["general", "domestic"]
SHIFT = np.arange(-16, 17, 2)
WIDTH = np.arange(-8, 9, 2)
MAX = 24


def evidence(p):
    at, pa, be, mid, ast = maps(p, ["atst", "passt", "asbeats", "m2d", "asit"])
    cp = maps(p, ["cp_atst", "cp_passt", "cp_beats"])
    generic = np.mean(
        [at[:, 768:776], pa[:, 768:776], be[:, :8], mid[:, :8], ast[:, :8]],
        axis=0,
        dtype="f",
    )
    spec = np.mean([v[:, 0] for v in cp], axis=0, dtype="f")
    return np.column_stack([generic.max(1), spec])


def grid(p):
    # Repeat the original 40 ms cell, using 20 ms indices only for exact 0.5 s hops.
    e = evidence(p)
    g, st = boundaries(p)
    files = index(p)["files"]
    base = np.array([r[2] for r in files])[g]
    limit = np.array([r[3] for r in files])[g]
    loc = (np.arange(len(g)) - st[g])[:, None] * 25 + np.arange(-MAX, 50 + MAX)
    frame = base[:, None] + loc // 2
    active = (frame >= base[:, None]) & (frame < limit[:, None])
    values = e[np.clip(frame, 0, len(e) - 1)]
    values[~active] = -25.0
    if not np.isfinite(values).all():
        raise ValueError("bad timing")
    return values


def pool(x, k, dt, add):
    first = MAX + dt - add
    last = MAX + dt + 50 + add
    if not 0 <= first < last <= x.shape[1]:
        raise ValueError("offset")
    return x[:, first:last, k].max(1)


def train(branch):
    audio = []
    label = []
    for p in TRAIN[branch]:
        z = grid(p)
        g, st = boundaries(p)
        ok = usable(p)[g]
        y = truth(p)
        # Focus on timing within recordings, not the recognition of an empty file.
        pick = ok & np.maximum.reduceat(y, st)[g]
        audio.append(z[pick])
        label.append(y[pick])
    x = np.concatenate(audio)
    y = np.concatenate(label)
    out = {}
    for k, t in enumerate(VIEWS):
        table = []
        for expansion in WIDTH:
            row = [
                float(average_precision_score(y, pool(x, k, dt, expansion)))
                for dt in SHIFT
            ]
            table.append(row)
        score = np.asarray(table)
        scale, lag = np.unravel_index(np.argmax(score), score.shape)
        base = score[len(WIDTH) // 2]
        global_shift = int(SHIFT[np.argmax(base)])
        variants = {
            "original": [0, 0],
            "delay": [global_shift, 0],
            "span": [int(SHIFT[lag]), int(WIDTH[scale])],
        }
        out[t] = {"scores": table, "recipes": variants}
        print(
            branch,
            t,
            variants,
            round(base[len(SHIFT) // 2], 6),
            round(score.max(), 6),
            flush=True,
        )
    save(
        {
            "parts": TRAIN[branch],
            "cases": out,
            "step_ms": 20,
            "lag": SHIFT.tolist(),
            "expansion": WIDTH.tolist(),
            "training_windows": len(y),
        },
        RES / (branch + "_lag.json"),
    )


def apply(p, branch):
    d = json.loads((RES / (branch + "_lag.json")).read_text())
    x = grid(p)
    for j, t in enumerate(VIEWS):
        for k, (lag, width) in d["cases"][t]["recipes"].items():
            z = pool(x, j, lag, width)
            np.save(CACHE / p / (branch + "_" + t + "_" + k + ".npy"), z)


def options(branch):
    out = {}
    for mode in ("original", "delay", "span"):
        out[mode] = []
        for name in VIEWS:
            q = branch + "_" + name + "_" + mode
            out[name + "_" + mode] = [q]
            out[mode].append(q)
    return out


def evaluate(branch):
    p = "valid" if branch == "b37" else "cal"
    train(branch)
    apply(p, branch)
    if p == "cal":
        apply("weak", branch)
    a = (
        ["v20_" + k for k in ("wav", "yam", "question", "shape")]
        if p == "valid"
        else []
    )
    describe(p, branch + "_check", options(branch), a, ["b18_chain"] if a else [], RES)


def verify():
    obj = Record(ROOT)
    pairs = []
    for branch, p in [("b37", "valid"), ("w37", "cal")]:
        key = branch + "_check"
        add(obj, p, key, options(branch))
        for view in VIEWS:
            pairs.append(
                (
                    p,
                    key + "_" + view + "_original_single",
                    key + "_" + view + "_span_single",
                )
            )
        pairs.append((p, key + "_original", key + "_span"))
    obj.finish()
    run(ROOT, pairs, "intervals37")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=[*TRAIN, "record"])
    for k in ap.parse_args().names:
        if k == "record":
            verify()
        else:
            evaluate(k)
