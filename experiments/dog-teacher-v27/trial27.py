"""Signal preservation on training-only, controlled, speech-overlapping dog excerpts."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from assets27 import RES
from cache11 import CACHE
from fit12 import boundaries
from learning import save
from mix24 import backgrounds, candidates
from semantic import Semantic


def separate(device):
    if device == "mlx":
        from metal27 import Metal

        return Metal().infer
    from model27 import Separator

    model = Separator(device)

    def run(x):
        q = torch.tensor(x[None], device=device)
        return model.infer(q)[0].cpu().numpy()

    return run


def sif(x, y):
    x = x.astype("d")
    y = y.astype("d")
    v = x - x.mean()
    rows = y - y.mean(1, keepdims=True)
    scaled = (rows @ v)[:, None] / max(v @ v, 1.0e-13) * v
    clean = (scaled**2).sum(1)
    noise = ((rows - scaled) ** 2).sum(1)
    return 10 * np.log10((clean + 1.0e-12) / (noise + 1.0e-12))


def samples(count):
    rng = np.random.default_rng(2701)
    source = candidates()
    items = []
    for k in sorted(source):
        sel = [z for z in source[k] if z[3] > 0.93]
        if sel:
            items.append(sel[int(rng.integers(len(sel)))][0])
    raw = backgrounds()
    preds = {}
    for p in ("room", "extra", "animal"):
        _g, st = boundaries(p)
        preds[p] = (np.load(CACHE / p / "yam.npy")[:, 0], st)
    bg = []
    for x, p, i in raw:
        scores, st = preds[p]
        offset = st[i]
        a = scores[offset : offset + 19]
        if a.max() > 0.6:
            j = a.argmax()
            start = max(0, min(len(x) - 64000, int(j * 8000 + 8000 - 32000)))
            bg.append(x[start : start + 64000])
    print("available", len(items), len(bg), flush=True)
    if count > min(len(items), len(bg)):
        raise ValueError("not enough material")
    order = rng.permutation(len(items))[:count]
    back = rng.permutation(len(bg))[:count]
    for k, j in zip(order, back, strict=True):
        dog = items[k]
        y = bg[j].copy()
        y -= y.mean()
        start = (len(y) - len(dog)) // 2
        x = np.zeros_like(y)
        x[start : start + len(dog)] = dog
        scale = lambda a: max(1.0e-6, np.sqrt(np.mean(a**2)))
        x *= scale(y[start : start + len(dog)]) / scale(dog)
        yield x, y, len(dog)


def test(device, v8, n):
    data = list(samples(n))
    run = separate(device)
    tagger = Semantic(v8 / "yamnet.h5", "cpu")
    records = []
    for idx, (x, y, samples_n) in enumerate(data):
        for db in (-6.0, 0.0, 9.0):
            target = x * 10 ** (db / 20.0)
            mixture = y + target
            gain = 0.6 / np.max(abs(mixture))
            signal = mixture * gain
            split = run(signal)
            whole = np.vstack([signal, split])
            windows = whole[:, 24000:40000]
            level = np.sqrt((windows**2).mean(1))
            gain = np.minimum(20.0, 0.08 / np.maximum(level, 0.001))
            p = tagger.infer(windows * gain[:, None])[0]
            score = p[:, 69:76].max(1)
            # Choose from separated outputs without consulting the clean foreground.
            pick = int(score[1:].argmax() + 1)
            r = sif(target, whole)
            records.append(
                {
                    "db": int(db),
                    "samples": samples_n,
                    "original": float(r[0]),
                    "score": float(r[pick]),
                    "oracle": float(r[1:].max()),
                    "before": float(score[0]),
                    "after": float(score[pick]),
                }
            )
        if (idx + 1) % 8 == 0:
            print(idx + 1, time.strftime("%T"), flush=True)
    out = {}

    def summarize(rows):
        v = {k: np.array([s[k] for s in rows]) for k in rows[0]}
        return {
            "n": len(rows),
            "sisdr_db": {
                k: float(np.median(v[k])) for k in ("original", "score", "oracle")
            },
            "median_change": float(np.median(v["score"] - v["original"])),
            "better": int((v["score"] > v["original"]).sum()),
            "dog_score": {k: float(np.median(v[k])) for k in ("before", "after")},
            "dog_over_half": {k: int((v[k] >= 0.5).sum()) for k in ("before", "after")},
        }

    for db in [-6, 0, 9]:
        rows = [s for s in records if s["db"] == db]
        out[str(db)] = summarize(rows)
        print(db, out[str(db)], flush=True)
    for tag, flag in [("short", True), ("long", False)]:
        rows = [s for s in records if (s["samples"] <= 5600) == flag]
        if rows:
            out[tag] = summarize(rows)
    save({"sources": n, "branch": device, "results": out}, RES / "trial27.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--number", type=int, default=48)
    args = ap.parse_args()
    torch.set_num_threads(1)
    test(args.device, args.v8, args.number)
