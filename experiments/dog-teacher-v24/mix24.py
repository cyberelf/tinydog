"""Make additional, weakly localized training scenes; no new evaluation labels."""

import json
from collections import Counter, defaultdict

import numpy as np
from assets24 import RES, STORE
from cache11 import CACHE, index, waves
from clean14 import usable
from corpus24 import inputs, wave
from fit12 import boundaries
from learn13 import truth
from learning import save
from prepare11 import write_pcm
from scipy.ndimage import binary_closing, binary_opening
from targets import wins

SR = 16000
LENGTH = 10 * SR


def crop(y):
    power = np.mean(y[: len(y) // 160 * 160].reshape(-1, 160) ** 2, 1)
    db = 10 * np.log10(np.maximum(1e-12, power))
    top = float(db.max())
    floor = float(np.quantile(db, 0.10))
    if top < -52 or top - floor < 11:
        return
    mask = db >= max(floor + 4, top - 23)
    mask = np.pad(mask, (20, 20))
    present = binary_closing(binary_opening(mask, np.ones(3)), np.ones(12))[20:-20]
    ids = np.flatnonzero(np.diff(np.r_[False, present, False].astype(int))).reshape(
        -1, 2
    )
    events = []
    for i, j in ids:
        if j - i < 6 or db[i:j].max() < top - 13:
            continue
        events.append((int(max(0, i - 2) * 160), int(min(j + 3, len(db)) * 160)))
    if not events:
        return
    a = events[0][0]
    b = events[-1][1]
    x = y[a:b].copy()
    if len(x) < 2200:
        return
    x -= x.mean()
    ramp = np.sin(np.linspace(0, np.pi / 2, 192)) ** 2
    x[:192] *= ramp
    x[-192:] *= ramp[::-1]
    return x, [(l - a, r - a) for l, r in events]


def candidates():
    rows, data = inputs()
    use = np.load(STORE / "ready24.npy")
    if np.any(use & ~np.load(STORE / "screen24.npy")):
        raise ValueError("unsafe IDs")
    q = np.load(STORE / "scores24.npz")
    g = q["id"]
    p = q["p"]
    tm = q["t"]
    cols = np.r_[np.flatnonzero(np.r_[True, np.diff(g) != 0]), len(g)]
    out = defaultdict(list)
    for a, b in zip(cols[:-1], cols[1:]):
        i = g[a]
        if not use[i]:
            continue
        v = p[a:b]
        if (
            v[:, 132].max() >= 0.008
            or v[:, 0].max() >= 0.12
            or v[:, 76:81].max() >= 0.02
        ):
            continue
        j = int(np.argmax(v[:, 69]))
        if v[j, 69] < 0.80:
            continue
        info = rows[i]
        y = wave(info, data)
        start = tm[a + j]
        cut = crop(y[start : start + SR])
        if cut is None:
            continue
        z, parts = cut
        out[info["dog"]].append((z, parts, int(i), float(v[j, 69]), info["video"]))
    return out


def backgrounds():
    bank = []
    for p in ["room", "extra", "animal"]:
        g, st = boundaries(p)
        yam = np.load(CACHE / p / "yam.npy")
        if len(yam) != len(g):
            raise ValueError("unaligned")
        prob = np.maximum.reduceat(yam, st, axis=0)
        ok = (
            usable(p, True)
            & ~truth(p, "dog")
            & (prob[:, 132] < 0.012)
            & (prob[:, 69] < 0.10)
        )
        for i, (_, x) in enumerate(waves(p)):
            if not ok[i] or len(x) < LENGTH * 0.95:
                continue
            x = x[:LENGTH]
            if len(x) < LENGTH:
                x = np.pad(x, (0, LENGTH - len(x)))
            if np.mean(x * x) < 1.0e-7:
                continue
            bank.append((x, p, i))
    return bank


def make():
    src = candidates()
    bg = backgrounds()
    rng = np.random.default_rng(2437)
    # Round robin over the anonymised dogs. One crop per accepted sequence.
    for k in src:
        rng.shuffle(src[k])
    names = []
    while True:
        keys = sorted(k for k in src if src[k])
        if not keys:
            break
        for k in rng.permutation(keys):
            names.append((k, *src[k].pop()))
    if len(names) < 180 or len(bg) < 150:
        raise ValueError("insufficient input")
    print("foreground", len(names), "dogs", len(src), "background", len(bg), flush=True)
    n = min(1152, len(names))
    ids = np.concatenate([rng.permutation(len(bg)) for _ in range(1 + n // len(bg))])[
        :n
    ]
    offsets = 0
    meta = []

    def generate():
        nonlocal offsets
        for i, ix in enumerate(ids):
            raw, p, j = bg[ix]
            x = raw.copy()
            x -= np.mean(x)
            nrg = np.sqrt(np.mean(x * x))
            n_sounds = 1
            left = len(names) - offsets - (n - i)
            if left > 0 and rng.random() < min(1.0, left / (n - i)):
                n_sounds += 1
            if left >= 2 and rng.random() < 0.22:
                n_sounds += 1
            starts = np.sort(rng.choice(4, size=n_sounds, replace=False))
            events = []
            details = []
            for block in starts:
                dog, z, parts, k, conf, video = names[offsets]
                offsets += 1
                # Vary SNR, gain and position independently from the evaluation grid.
                start = int(block * 40000 + rng.integers(0, 40001 - len(z)))
                snr = float(rng.uniform(-6.0, 19.0))
                level = np.sqrt(np.mean(z * z))
                norm = np.clip(nrg / level, 1.0e-4, 1.0e4) * 10 ** (snr / 20)
                x[start : start + len(z)] += z * norm
                events.extend(
                    [(int(start + a) / SR, int(start + b) / SR) for a, b in parts]
                )
                details.append(
                    dict(source=k, dog=dog, video=video, snr=snr, confidence=conf)
                )
            peak = float(np.max(abs(x)))
            x = x * (rng.uniform(0.23, 0.94) / max(peak, 1.0e-9))
            if not np.isfinite(x).all():
                raise ValueError("invalid mixture")
            meta.append(dict(background=[p, j], events=events, parts=details))
            yield f"mix24/{i:04d}", x.astype("f")

    write_pcm("mix24", generate())
    save(meta, STORE / "train24.json")
    parts = [w for m in meta for w in m["parts"]]
    check = targets()
    if len(index("mix24")["files"]) != n or len(check) != 19 * n:
        raise ValueError("size")
    res = dict(
        files=n,
        eligible=len(names),
        insertions=len(parts),
        dogs=len({r["dog"] for r in parts}),
        videos=len({r["video"] for r in parts}),
        background_count=len(bg),
        background_use=dict(Counter(m["background"][0] for m in meta)),
        events=sum(len(m["events"]) for m in meta),
        windows=len(check),
        positive=int(check.sum()),
        snr=[-6, 19],
    )
    if len(parts) != len({r["source"] for r in parts}):
        raise ValueError("repeated foreground")
    print(res, flush=True)
    save(res, RES / "mix24.json")


def targets():
    obj = json.loads((STORE / "train24.json").read_text())
    return np.concatenate([wins(m["events"], LENGTH) for m in obj])


if __name__ == "__main__":
    make()
