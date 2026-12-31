"""Each native specialist block is 10 s. Map a 250 ms training grid and a
500 ms evaluation grid to the block containing the center of each decision.
"""

import argparse
from dataclasses import dataclass

import numpy as np
from cache11 import index
from clean14 import usable
from fit12 import boundaries
from learn13 import refs, truth
from taps32 import COUNT, read

PARTS = {"b32": ["strong"], "w32": ["room"], "w32more": ["room", "animal", "extra"]}
TRAIN = frozenset(p for parts in PARTS.values() for p in parts)
START = np.arange(37) / 4.0
TIME = (np.arange(COUNT) + 0.5) * 10.0 / COUNT


@dataclass
class Clock:
    files: np.ndarray
    valid: np.ndarray
    owner: np.ndarray
    n: int
    labels: np.ndarray | None
    weight: np.ndarray | None


def covered(t0, t1, events):
    result = np.zeros_like(t0, dtype=bool)
    for a, b in events:
        result |= (t0 < b) & (t1 > a)
    return result


def mapping(p, training=False):
    if training and p not in TRAIN:
        raise ValueError("training data only")
    data = index(p)
    rows = data["chunks"]
    files = data["files"]
    g, st = boundaries(p)
    total = len(rows)
    ix = np.empty(total, int)
    owner = np.zeros((total, len(START)), bool)
    valid = np.zeros((total, COUNT), bool)
    y = np.zeros((total, COUNT + len(START)), "f") if training else None
    w = np.ones(total, "f") if training else None
    labels = refs(p) if training else None
    pos = 0
    lookup = []
    for j, (_, n, a, b) in enumerate(files):
        k = a
        while k < b:
            lo, hi, l, r = rows[pos]
            if lo != k or r - l != hi - lo:
                raise ValueError("wave timeline")
            ix[pos] = j
            offset = lo - a - l
            if offset % 200 or offset < 0:
                raise ValueError("unexpected stride")
            base = offset * 0.04
            # Count a stored frame once, even if it was embedded in two blocks.
            valid[pos] = (
                (TIME >= l * 0.04) & (TIME < r * 0.04) & (TIME + base < n / 16000.0)
            )
            sel = (
                (START + 0.5 >= l * 0.04)
                & (START + 0.5 < r * 0.04)
                & ((START + 1.0 + base) * 16000 <= n + 0.00001)
            )
            if not offset and n < 16000:
                sel[0] = True
            owner[pos] = sel
            slot = np.flatnonzero(sel[::2])
            lookup.extend(st[j] + offset * 2 // 25 + slot)
            if training:
                events = labels[j]["broad"]
                dt = 5.0 / COUNT
                y[pos, :COUNT] = covered(base + TIME - dt, base + TIME + dt, events)
                y[pos, COUNT:] = covered(base + START, base + START + 1.0, events)
                if p == "animal":
                    w[pos] = 0.63
                elif p == "extra":
                    w[pos] = 0.8 if events else 0.24
            pos += 1
            k = hi
    if pos != total or not np.array_equal(lookup, np.arange(len(g))):
        raise ValueError("coverage " + p)
    if training and not np.array_equal(y[:, COUNT::2][owner[:, ::2]], truth(p)):
        raise ValueError("original window labels changed")
    return Clock(ix, valid, owner, len(g), y, w)


def block(p, training=False):
    c = mapping(p, training)
    x = read(p)
    if len(x) != len(c.files):
        raise ValueError("block mismatch")
    if not training:
        return x, c.owner[:, ::2]
    keep = usable(p)[c.files]
    if not c.valid[keep].any(1).all():
        raise ValueError("empty training example")
    weights = np.column_stack([c.valid, c.owner]) * c.weight[:, None]
    return x[keep], c.labels[keep], weights[keep]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for p in ap.parse_args().parts:
        c = mapping(p, p in TRAIN)
        print(
            p,
            len(c.files),
            int(c.valid.sum()),
            int(c.owner.sum()),
            int(c.owner[:, ::2].sum()),
            flush=True,
        )
