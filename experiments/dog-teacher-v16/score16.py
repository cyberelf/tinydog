"""Score chosen acoustic questions without reading a single label or source name."""

from pathlib import Path
import argparse
import time
import numpy as np
import mlx.core as mx
from input16 import Recordings, CACHE, segments
from omni16 import Thinker, QUESTIONS


def evaluate(part, model, questions, limit=None, step=10):
    clips = Recordings(part)
    root = CACHE / part
    key = "q16_" + "_".join(questions)
    path = root / (key + ".npy")
    work = path.with_suffix(".work.npy")
    if path.exists():
        return np.load(path)
    n = len(clips)
    if not work.exists():
        np.save(work, np.full((n, len(questions)), np.nan, dtype="f"))
    z = np.load(work, mmap_mode="r+")
    if z.shape != (n, len(questions)):
        raise ValueError("cache mismatch")
    start = time.time()
    print(part, "begin", n, questions, time.strftime("%T"), flush=True)
    count = 0
    for i in range(n):
        if np.isfinite(z[i]).all():
            continue
        if limit is not None and count >= limit:
            break
        values = []
        for _, x in segments(clips[i]):
            score, _ = model.score(x, questions)
            if not np.isfinite(score).all():
                raise ValueError("nonfinite")
            values.append(score)
        z[i] = np.max(values, axis=0)
        count += 1
        if count in (1, 4) or count % step == 0:
            z.flush()
            print(
                part,
                "next",
                i + 1,
                n,
                "s/clip",
                round((time.time() - start) / count, 2),
                "GB",
                round(mx.get_peak_memory() / 1.0e9, 2),
                flush=True,
            )
    z.flush()
    if np.isfinite(z).all():
        work.replace(path)
        for j, k in enumerate(questions):
            # Positive scale constant is fixed. The grouped calibrator fits coefficients.
            np.save(root / ("tag16_" + k + ".npy"), np.array(z[:, j] / 2, dtype="f"))
        print("done", part, round(time.time() - start, 1), flush=True)
    return z


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--questions", nargs="+", choices=QUESTIONS, default=["dog"])
    ap.add_argument("--assets", type=Path, default=Path("models/omni16"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    mx.set_cache_limit(400 * 1024**2)
    net = Thinker(a.assets)
    for p in a.parts:
        evaluate(p, net, a.questions, a.limit)
