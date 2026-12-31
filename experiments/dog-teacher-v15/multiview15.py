"""Re-encode deterministic time transforms, then project onto the original 40 ms clock.
Never pool different recordings in one context. Only padding uses generated samples.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from cache11 import CACHE, index, waves
from frames import BLOCK, HOP
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
LENGTH = BLOCK * HOP
VIEWS = (
    "center",
    "early",
    "tile",
    "faster",
    "slower",
    "gain",
    "shrink",
    "reverse",
    "repeat",
    "islands",
)
ENC = ("atst", "passt")


def windows(w, n, style):
    # u is the original sample time of each feature center.
    u = (np.arange(n, dtype="d") + 0.5) * HOP
    assert n == (len(w) + HOP - 1) // HOP and style in VIEWS
    x = w
    if style in ("faster", "slower", "shrink"):
        up, down = {"faster": (9, 10), "slower": (10, 9), "shrink": (4, 5)}[style]
        x = resample_poly(x, up, down).astype("f")
        u *= up / down
    if style == "gain":
        x = x * min(12.0, 0.86 / max(0.001, float(np.abs(x).max())))
    reverse = style == "reverse"
    if reverse:
        x = x[::-1]
    # Nonoverlapping output spans, with surrounding waveform for context.
    if style == "islands":
        step = 50
    elif len(x) <= LENGTH - 2 * HOP:
        step = n
    else:
        step = min(150, int(150 * n * HOP / len(x)))
    for i in range(0, n, step):
        j = min(n, i + step)
        t = u[i:j]
        center = 0.5 * (t[0] + t[-1])
        start = round(center / HOP) * HOP - LENGTH // 2
        if style not in ("center", "faster", "reverse"):
            start += HOP // 2
        if style == "early" and step == n:
            start = -min(7 * HOP, (LENGTH - len(x)) // 2)
        if style == "tile" and step == n:
            start = -(LENGTH - len(x)) // 4
        loc = t - start
        if reverse:
            start = len(x) - (start + LENGTH)
            loc = LENGTH - loc
        y = np.zeros(LENGTH, dtype="f")
        l = max(0, start)
        r = min(len(x), start + LENGTH)
        if style == "islands":
            l = max(l, i * HOP - min(HOP * 6, i * HOP))
            r = min(r, j * HOP + HOP * 6)
        y[l - start : r - start] = x[l:r]
        if style in ("tile", "repeat"):
            # Repeat only within the same recording. Preserve a 200 ms silent gap.
            period = len(x) + 5 * HOP
            idx = np.arange(start, start + LENGTH) % period
            mask = idx < len(x)
            y[mask] = x[idx[mask]]
        coord = loc / HOP - 0.5
        if coord.min() < -1 or coord.max() > BLOCK:
            raise ValueError((n, i, j, style))
        yield y, slice(i, j), coord.clip(0, BLOCK - 1)


def extract(p, key, style, net, batch=14):
    path = CACHE / p / ("mv15_" + key + "_" + style + ".npy")
    if path.exists():
        return
    t = time.time()
    m = index(p)["files"]
    bank = np.full((m[-1][3], 20), np.nan, dtype="f2")
    pending = []

    def run():
        x = np.stack([v[0] for v in pending])
        result = net(x)[:, :, 768:].astype("f")
        for (_, s, u), z in zip(pending, result, strict=True):
            a = u.astype("i4")
            weight = (u - a)[:, None]
            bank[s] = (1.0 - weight) * z[a] + weight * z[np.minimum(a + 1, BLOCK - 1)]
        pending.clear()

    for k, ((_, w), (_, n, a, b)) in enumerate(zip(waves(p), m, strict=True)):
        if k % 500 == 0:
            print(p, key, style, k, len(m), time.strftime("%T"), flush=True)
        for x, s, u in windows(w, b - a, style):
            pending.append((x, slice(a + s.start, a + s.stop), u))
            if len(pending) >= batch:
                run()
    if pending:
        run()
    if not np.isfinite(bank).all():
        raise ValueError("missing outputs")
    np.save(path, bank)
    print(p, key, style, "seconds", round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    import torch
    from backbone import Encoder

    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--styles", nargs="+", choices=VIEWS, required=True)
    ap.add_argument("--enc", nargs="+", choices=ENC, default=list(ENC))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=14)
    a = ap.parse_args()
    torch.set_num_threads(2)
    for k in a.enc:
        model = Encoder(k, a.device)
        for style in a.styles:
            for p in a.parts:
                extract(p, k, style, model, a.batch)
        del model
