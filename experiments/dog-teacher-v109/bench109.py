"""Sequential CPU check against stored MPS-frontend predictions, with measured compute."""

from pathlib import Path
import argparse
import json
import platform
import numpy as np
import torch
from cache11 import index, waves
from rolling103 import ends
from live109 import RES, Live, State, STEP, RATE, args


def stats(x):
    return {
        k: float(v)
        for k, v in zip(
            ["median", "p90", "p95", "p99", "worst"],
            np.percentile(x, [50, 90, 95, 99, 100]),
            strict=True,
        )
    }


def run(a, mode, part, title, cut):
    live = Live(a.yam, a.models, mode)
    reference = None
    if a.cache is not None:
        with np.load(a.cache / f"{title}_{part}_raw.npz") as f:
            z = f[mode + "_early"]
        reference = 0.6 * z[:, 4] + 0.4 * z[:, 5]
    cold = live.feed(State(cut), np.zeros(STEP, dtype="f"))
    vals = []
    lag = []
    scores = []
    signals = []
    alerts = []
    start = 0
    frame = 0
    # The file selection is fixed, without inspecting labels, file names or predictions.
    n = len(index(part)["files"])
    take = set(np.linspace(0, n - 1, a.clips, dtype=int).tolist())
    for i, (_, wave) in enumerate(waves(part)):
        ticks = ends(len(wave))
        if i in take:
            st = State(cut)
            last = 0.0
            for j, x in enumerate(range(0, len(wave), STEP)):
                reply = live.feed(st, wave[x : x + STEP])
                dt = reply["compute_ms"]
                t = reply["heard"]
                if int(round(t * RATE)) != ticks[j]:
                    raise ValueError("unexpected clock")
                vals.append(dt)
                last = max(last, t) + dt / 1000
                lag.append((last - t) * 1000)
                if reference is not None:
                    scores.append(abs(reply["score"] - reference[start + j]))
                    signals.append((reply["active"] == (reference[start + j] >= cut)))
                if reply["alarm"]:
                    alerts.append(t)
            frame += len(wave)
        start += len(ticks)
    if reference is not None and start != len(reference):
        raise ValueError("comparison length")
    out = dict(
        threads=a.threads,
        mode=mode,
        part=part,
        clips=len(take),
        duration_s=frame / RATE,
        samples=len(vals),
        cold_ms=cold["compute_ms"],
        latency_ms=stats(vals),
        queue_ms=stats(lag),
        slower_than_tick=sum(t > 100 for t in vals),
        work_fraction=sum(vals) / 1000 * RATE / frame,
        backend=platform.machine(),
        pytorch=str(torch.__version__),
        cut=cut,
        alarms=len(alerts),
    )
    if reference is not None:
        out.update(score_error=stats(scores), changed=int((~np.array(signals)).sum()))
        if out["score_error"]["p99"] > 0.04 or out["changed"] > 1 + len(vals) * 0.01:
            raise ValueError(out)
    print(json.dumps(out), flush=True)
    RES.mkdir(exist_ok=True)
    (RES / f"bench109_{part}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    args(p)
    p.add_argument("--clips", type=int, default=12)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(a, "voice", "valid", "first104", 0.75)
    run(a, "room", "cal", "firsthome104", 1.25)
