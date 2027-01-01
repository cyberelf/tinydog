"""Replay a single-source causal detector. Account for inference and queued work.

Audio capture, decoding, network transport, I/O and process startup are excluded.
Each recording starts with an empty history and an idle worker. A clip's final
partial tick is processed at its actual end. Calibration belongs to V104.
"""

from pathlib import Path
from argparse import ArgumentParser
import json
import platform
import numpy as np
import onnxruntime as ort
from cache11 import waves
from causal104 import RES as BASE, TMP
from event102 import Alert, count_file, summarize
from rolling103 import DEV
from score103 import development
from bench109 import stats
from ort110 import MODELS, RES, RATE, STEP, Fast, State


def replay(p, threads=1, folder=MODELS):
    d, _, _ = development(p)
    mode, title = ("voice", "first104") if p == "valid" else ("room", "firsthome104")
    key = mode + "_early"
    original = json.loads((BASE / f"{title}_{p}.json").read_text())[key + "_start"]
    cuts = original["cuts"]
    with np.load(TMP / f"{title}_{p}_raw.npz") as f:
        z = f[key]
    ref = 0.6 * z[:, 4] + 0.4 * z[:, 5]
    if len(ref) != len(d.g):
        raise ValueError("length")
    live = Fast(folder, mode, threads)
    cold = live.feed(State(0), np.zeros(STEP, dtype="f"))
    elapsed = []
    lag = []
    delta = []
    changed = 0
    steps = 0
    duration = 0.0
    ideal = []
    real = []
    for i, (_, x) in enumerate(waves(p)):
        if d.fold[i] < 0:
            continue
        if len(x) != d.n[i]:
            raise ValueError("audio layout")
        cut = cuts[d.fold[i]]
        s = State(cut)
        last = 0.0
        sent = []
        tick = []
        for j, start in enumerate(range(0, len(x), STEP)):
            k = d.starts[i] + j
            a = live.feed(s, x[start : start + STEP])
            t = a["heard"]
            if t != d.times[k]:
                raise ValueError("clock")
            dt = a["compute_ms"]
            last = max(last, t) + dt / 1000
            elapsed.append(dt)
            lag.append((last - t) * 1000)
            delta.append(abs(a["score"] - float(ref[k])))
            changed += int(a["active"] != bool(ref[k] >= cut))
            if a["alarm"]:
                sent.append(Alert(t, last))
                tick.append(Alert(t, t))
        duration += len(x) / RATE
        real.append(count_file(d.truth[i], len(x) / RATE, sent))
        ideal.append(count_file(d.truth[i], len(x) / RATE, tick))
        steps += 1
        if steps % 50 == 0:
            print(p, steps, len(elapsed), stats(elapsed), changed, flush=True)
    if steps != int((d.fold >= 0).sum()) or len(elapsed) != d.cnt[d.fold >= 0].sum():
        raise ValueError("coverage")
    measured = summarize(real)
    naive = summarize(ideal)
    if not changed and any(
        naive[k] != original[k] for k in ["metrics", "fast", "episodes", "alarms"]
    ):
        raise ValueError("replay")
    result = dict(
        part=p,
        mode=mode,
        threads=threads,
        clips=steps,
        duration_s=duration,
        samples=len(elapsed),
        cold_ms=cold["compute_ms"],
        latency_ms=stats(elapsed),
        queue_ms=stats(lag),
        slower_than_tick=sum(t > 100 for t in elapsed),
        work_fraction=sum(elapsed) / 1000 / duration,
        backend=platform.machine(),
        ort=ort.__version__,
        score_error=stats(delta),
        changed=changed,
        audio_time=naive,
        with_queue=measured,
        cuts=cuts,
    )
    print(
        p,
        naive["metrics"],
        naive["fast"],
        measured["metrics"],
        measured["fast"],
        stats(lag),
        changed,
        flush=True,
    )
    if result["score_error"]["p99"] > 0.04 or changed > 1 + len(elapsed) * 0.01:
        raise ValueError("verification")
    RES.mkdir(exist_ok=True)
    (RES / f"bench110_{p}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("parts", choices=DEV, nargs="+")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--models", type=Path, default=MODELS)
    a = ap.parse_args()
    for part in a.parts:
        replay(part, a.threads, a.models)
