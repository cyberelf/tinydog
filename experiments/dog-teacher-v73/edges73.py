"""Align rising and falling dog-call boundaries to a common edge, at 20 ms resolution."""

import argparse
import time
from pathlib import Path

import numpy as np
from cache11 import index
from clean14 import usable
from data17 import make_features
from fit12 import boundaries
from learn13 import refs
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("change73")
TRAIN = ("strong", "room", "animal", "extra")


def anchors(p, training=False):
    if training and p not in TRAIN:
        raise ValueError("train only")
    events = refs(p) if training else None
    use = usable(p) if training else None
    pack = []
    for i, (_, n, l, r) in enumerate(index(p)["files"]):
        # Units are tenths of a second. Do not count a partial final second.
        last = max(0, (n - 16000) // 1600)
        t = np.arange(0, last + 1, 1 if training else 5)
        if training:
            if not use[i]:
                continue
            y = np.zeros(len(t), bool)
            for a, b in events[i]["broad"]:
                y |= (t / 10.0 < b) & ((t + 10) / 10.0 > a)
            if not np.array_equal(y[::5], wins(events[i]["broad"], n)):
                raise ValueError("misaligned target")
            prev = np.where(t >= 5, y[(t - 5).clip(0)], False)
            nxt = np.where(t + 5 <= last, y[(t + 5).clip(max=last)], False)
            take = prev ^ nxt
            direction = np.where(nxt[take], 1, -1)
            label = y[take]
            t = t[take]
        else:
            direction = np.tile([1, -1], len(t))
            t = np.repeat(t, 2)
            label = np.full(len(t), -1)
        anchor = (t + 10 * (direction > 0)) * 5
        # start at 0, or end at the true final decision, also have only one neighbour.
        edge = np.where(direction > 0, t < 5, t + 5 > last)
        pack.append(
            np.column_stack([np.full(len(t), i), t, anchor, direction, label, edge])
        )
    a = np.vstack(pack).astype("i")
    if not training and (
        not np.array_equal(a[::2, 0], boundaries(p)[0])
        or not np.all(a[::2, 3] == 1)
        or not np.all(a[1::2, 3] == -1)
    ):
        raise ValueError("evaluation order")
    return a


def frame(x):
    # Preserve frame-local scores. Use relative energy, periodicity and spectrum for timing.
    z = [x[:, k : k + 20] for k in [0, 20, 40, 80, 120]]
    dog = np.stack([s[:, :8].max(1) for s in z], axis=1)
    mean = np.mean(z, 0)
    cp = x[:, 160:169]
    mobile = (x[:, 169:207] + x[:, 207:245]) * 0.5
    voice = mean[:, 12:18].max(1)
    tags = np.column_stack(
        [
            dog.mean(1),
            cp[:, ::3].mean(1),
            mean[:, 1:4].max(1),
            mean[:, 4:7].max(1),
            mean[:, 7],
            voice,
            mean[:, 10:12].max(1),
            dog.std(1),
            dog,
            cp[:, ::3],
            mobile[:, 2:9].max(1),
            mean[:, 0],
            mean[:, 8:10].max(1),
        ]
    )
    v = x[:, 252:364].reshape(-1, 2, 28)
    a = v.mean(1)
    a[:, 0] = v[:, :, 0].max(1)
    tone = a[:, [16, 19, 22, 25]]
    b = x[:, 364:428].reshape(-1, 32)
    channels = b.reshape(-1, 8, 4).mean(2)
    fl = x[:, 428:492].reshape(-1, 32)
    fall = -x[:, 492:].reshape(-1, 32)
    low = np.column_stack(
        [
            a[:, 0],
            a[:, 1],
            a[:, 3],
            a[:, 4],
            tone.max(1),
            fl.mean(1),
            fall.mean(1),
            a[:, 6],
            a[:, 7],
            a[:, 8:12],
            tone,
            channels,
        ]
    )
    return tags, low


def describe(frame_score, wave, ix, sign, edge):
    center = 50
    t = ix // 2
    a = frame_score[t]
    w = wave[ix]
    # Put the presumed sound on the right, also for falling edges.
    rise = np.where((sign < 0)[:, None], w[:, :, 6], w[:, :, 5])
    drop = np.where((sign < 0)[:, None], w[:, :, 5], w[:, :, 6])
    power = w[:, :, 0]
    core = np.concatenate(
        [a[:, :, :7], w[:, :, :5], rise[:, :, None], drop[:, :, None]], axis=2
    )
    out = [sign, edge]
    for length in [2, 5, 12, 25, 50]:
        left = core[:, center - length : center]
        right = core[:, center : center + length]
        m = left.mean(1)
        n = right.mean(1)
        l = left.max(1)
        r = right.max(1)
        out.extend([m, n, n - m, l, r, r - l])
    for m, n in [(0, 25), (25, 50), (50, 75), (75, 100)]:
        out.extend([a[:, m:n, 7:].mean(1), a[:, m:n, 7:].max(1), w[:, m:n, 7:].mean(1)])
    # Locate abrupt changes instead of relying on half-second averages.
    for u in [a[:, :, 0], a[:, :, 1], power, rise, drop]:
        l, r = u[:, 25:50], u[:, 50:75]
        win = u[:, 25:75]
        pos = win.argmax(1)
        diff = u[:, 5:] - u[:, :-5]
        slope = diff[:, 22:72]
        out.extend(
            [
                pos,
                l.argmax(1),
                r.argmax(1),
                slope.argmax(1),
                slope.max(1),
                slope[:, 23:28].mean(1),
                win.max(1) - win.mean(1),
            ]
        )
    # Similarity to timbre on the sound side and the quieter side.
    v = w[:, :, -8:]
    for width in (5, 15, 25):
        u = v[:, 50 - width : 50].mean(1)
        d = v[:, 50 : 50 + width].mean(1)
        near = np.sqrt(((u - d) ** 2).mean(1))
        outer = v[:, :25].mean(1)
        context = v[:, 75:].mean(1)
        out.extend(
            [
                near,
                np.sqrt(((u - context) ** 2).mean(1)),
                np.sqrt(((d - outer) ** 2).mean(1)),
                d - u,
            ]
        )
    return np.column_stack(out).astype("f")


def build(p, training=False):
    a = anchors(p, training)
    x = make_features(p)
    files = index(p)["files"]
    lo, hi = np.array([r[2:] for r in files]).T
    steps = np.arange(-50, 50)
    out = []
    for k in range(0, len(a), 128):
        idx, _, loc, direction, _, edge = a[k : k + 128].T
        start, end = lo[idx].min(), hi[idx].max()
        mat = np.asarray(x[start:end], dtype="f")
        z, w = frame(mat)
        # Reverse the order of cells, with the 20 ms cell just before the threshold at -1.
        t = loc[:, None] + np.where(direction[:, None] > 0, steps, -1 - steps)
        t = (
            np.clip(t, 0, 2 * (hi[idx] - lo[idx])[:, None] - 1)
            + 2 * (lo[idx] - start)[:, None]
        )
        out.append(describe(z, w, t, direction, edge))
    v = np.concatenate(out)
    if len(v) != len(a) or not np.isfinite(v).all():
        raise ValueError("feature rows")
    return v, a


def store(p):
    STORE.mkdir(exist_ok=True)
    training = p in TRAIN
    if not training and p not in ("valid", "cal", "weak"):
        raise ValueError("dev only")
    v, a = build(p, training)
    print(
        p,
        v.shape,
        int((a[:, 4] > 0).sum()),
        int((a[:, 5] > 0).sum()),
        time.strftime("%T"),
        flush=True,
    )
    np.savez(STORE / (p + ".npz"), x=v, meta=a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for part in ap.parse_args().parts:
        store(part)
