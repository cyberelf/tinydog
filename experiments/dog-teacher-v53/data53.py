"""Multi-label supervision drawn only from source-clean training examples.
Each 100 ms cell aggregates a non-overlapping fraction of the 40 ms grid.
The 1 s decision uses original timing even for the final partial cell.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from clock32 import mapping
from fit12 import boundaries
from learn13 import refs, truth
from learning import save
from tempo12 import inputs

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
HOME = ["room", "animal", "extra"]
DOG = [
    "Dog",
    "Bark",
    "Bow-wow",
    "Yip",
    "Whimper (dog)",
    "Howl",
    "Growling",
    "Pant (dog)",
]
N_AUX = 64
CELL = np.arange(100, dtype=float) / 10
COLS = 252
POOL = np.array([[2, 2, 1, 0, 0], [0, 0, 1, 2, 2]], dtype=np.float32) / 5
assert np.allclose(POOL.sum(1), 1) and np.allclose(POOL.sum(0), 0.4)


def key(part, name):
    if part not in HOME:
        raise ValueError("training data only")
    if part == "animal":
        return Path(name).stem
    return name[1:12] + "_" + str(round(1000 * float(name[13:].split("_")[0])))


def train_annotations():
    wanted = []
    for p in HOME:
        rows = index(p)["files"]
        wanted.extend(key(p, f[0]) for f, ok in zip(rows, usable(p), strict=True) if ok)
    if len(set(wanted)) != len(wanted):
        raise ValueError("same training recording twice")
    lookup = set(wanted)
    with open("mid_to_display_name.tsv") as f:
        tags = dict(csv.reader(f, delimiter="\t"))
    events = defaultdict(list)
    with open("audioset_train_strong.tsv") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for k, a, b, t in rd:
            if k in lookup:
                events[k].append((float(a), float(b), tags[t]))
    if set(events) != lookup:
        raise ValueError("training timestamp coverage")
    count = Counter(t for ev in events.values() for t in {r[2] for r in ev})
    extra = sorted(set(count) - set(DOG), key=lambda k: (-count[k], k))[
        : N_AUX - len(DOG)
    ]
    names = DOG + extra
    return events, names, {t: count[t] for t in names}


def read(p):
    path = CACHE / p / "tenContext53.npy"
    rows = index(p)["chunks"]
    if path.exists():
        z = np.load(path, mmap_mode="r")
        if z.shape != (len(rows), 100, COLS):
            raise ValueError("shape")
        return z
    # Use neighbouring audio from the same file for context in the two
    # margins of long clips. Losses still count each cell only once.
    x = (
        np.load(CACHE / p / "views17.npy", mmap_mode="r")[:, :COLS]
        if (CACHE / p / "views17.npy").exists()
        else inputs(p, ["tags"])[0]
    )
    if x.shape != (index(p)["files"][-1][3], COLS):
        raise ValueError("input shape")
    out = np.zeros((len(rows), 100, COLS), "f2")
    c = mapping(p)
    files = index(p)["files"]
    for i, (a, _b, l, _r) in enumerate(rows):
        lo = a - l
        hi = min(lo + 250, files[c.files[i]][3])
        if lo < files[c.files[i]][2] or hi <= lo:
            raise ValueError("wrong context")
        pad = np.zeros((250, COLS), "f")
        pad[: hi - lo] = x[lo:hi]
        out[i] = (POOL @ pad.reshape(50, 5, COLS)).reshape(100, COLS)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite audio features")
    np.save(path, out)
    return out


def load(p, annotations=None):
    train = annotations is not None
    if train and p not in HOME + ["strong"]:
        raise ValueError("forbidden training split")
    c = mapping(p, train)
    rows = index(p)
    ix = np.flatnonzero(usable(p)[c.files]) if train else np.arange(len(c.files))
    x = read(p)[ix]
    owner = c.owner[ix, ::2]
    valid = np.zeros((len(ix), 100), bool)
    context = np.zeros_like(valid)
    if train:
        events, names, _ = annotations
        name_ix = {t: i for i, t in enumerate(names)}
        labels = refs(p)
        y = np.zeros((len(ix), 100, 1 + N_AUX), "f")
    for j, i in enumerate(ix):
        f = c.files[i]
        tag, n, base, _ = rows["files"][f]
        a, _b, l, r = rows["chunks"][i]
        offset = a - base - l
        if offset % 200:
            raise ValueError("stride")
        start = CELL + offset // 25
        end = (np.arange(100) + 1) / 10 + offset // 25
        context[j] = start * 16000 < n
        valid[j] = (CELL >= l * 0.04) & (CELL < r * 0.04) & (start * 16000 < n)
        if train:
            for t, u in labels[f]["broad"]:
                y[j, :, 0][(start < u) & (end > t)] = 1.0
            if p != "strong":
                for t, u, label in events[key(p, tag)]:
                    if label in name_ix:
                        y[j, :, 1 + name_ix[label]][
                            (start < min(n / 16000, u)) & (end > t)
                        ] = 1.0
    if not valid.any(1).all():
        raise ValueError("empty example")
    if not train:
        if owner.sum() != len(boundaries(p)[0]):
            raise ValueError("decision grid")
        return x, context, owner
    decision = c.labels[ix, -37::2]
    recovered = y[:, :, 0].reshape(len(ix), 20, 5).max(2)
    bin_y = np.maximum(recovered[:, :-1], recovered[:, 1:])
    if not np.array_equal(bin_y[owner], decision[owner]):
        raise ValueError("cell union changed evaluation coverage")
    if not np.array_equal(decision[owner], truth(p)[usable(p)[boundaries(p)[0]]]):
        raise ValueError("reference mismatch")
    weights = c.weight[ix].copy()
    auxiliary = np.full(len(ix), float(p != "strong"), "f")
    return x, context, owner, decision, y, weights, auxiliary, valid


def verify():
    table = train_annotations()
    notes = {}
    for p in HOME + ["strong"]:
        x, _context, owner, decision, y, _weights, aux, valid = load(p, table)
        notes[p] = {
            "blocks": len(x),
            "owned": int(owner.sum()),
            "positive": int(decision[owner].sum()),
            "active": int(y[:, :, 0][valid].sum()),
            "auxiliary_positive": int(y[:, :, 1:][valid].sum()),
            "dog_disagreement": int(
                (
                    (y[:, :, 1:9].max(-1) != y[:, :, 0]) & valid & (aux[:, None] > 0)
                ).sum()
            ),
        }
        print(p, notes[p], flush=True)
    for p in ["cal", "valid", "weak"]:
        x, _v, m = load(p)
        print(p, len(x), m.sum(), flush=True)
    save(
        {"training": notes, "count": table[2], "classes": table[1]},
        RES / "supervision53.json",
    )


if __name__ == "__main__":
    verify()
