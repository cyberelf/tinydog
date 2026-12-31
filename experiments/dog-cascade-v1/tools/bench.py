"""Paired host CPU timings, with the real TFLite interpreter and the streaming firmware frontend."""

import platform
import tempfile
import time

import numpy as np
from audio4 import R, dump
from network import infer, setup
from prepare6 import index, pcm
from replay import compile_stream, run_clip
from support import check_frozen


def run_stream(data, lib, bypass, mode, model):
    t = time.process_time_ns()
    values = [run_clip(lib, x, bypass) for x in data]
    q, _g, on = [np.concatenate(v) for v in zip(*values)]
    p = time.process_time_ns()
    _z, _logits, calls, nn = infer(mode, q, on)
    f = time.process_time_ns()
    assert calls == on.sum()
    return {
        "input_ms": (p - t) / 1e6,
        "nn_ms": nn / 1e6,
        "total_ms": (f - t) / 1e6,
        "skipped": int(len(q) - calls),
        "calls": calls,
    }


def main():
    cfg = check_frozen()
    mode = "accuracy"
    setup(mode)
    out = {
        "platform": platform.machine() + "-" + platform.system(),
        "mode": mode,
        "note": "Median of 5 rotated trials. Preloaded PCM, C/C++ stream, Python wrapper and single-thread INT8 TFLite evaluation. CPU time, not ESP32 time.",
    }
    with tempfile.TemporaryDirectory(prefix="bench_") as td:
        alts = {
            k + "_" + str(r): compile_stream(td, k, r, mode)
            for k in ("raw", "mel")
            for r in (990, 1000)
        }
        alts = {"base": alts["mel_990"], **alts}
        for k in ("test", "fresh"):
            v = index(k)
            starts = np.flatnonzero(v["offsets"] == 0)
            chosen = np.sort(
                np.random.default_rng(189).choice(len(starts), 120, replace=False)
            )
            bounds = np.r_[starts, len(v["offsets"])]
            x = pcm(k)
            right = v["right"]
            data = [
                np.array(x[right[bounds[i]] - 1 : right[bounds[i + 1] - 1] + 1])
                for i in chosen
            ]
            trials = {tag: [] for tag in alts}
            for name, lib in alts.items():
                run_stream(data[:4], lib, name == "base", mode, cfg)
            for i in range(5):
                for name in np.roll(list(alts), i):
                    row = run_stream(data, alts[name], name == "base", mode, cfg)
                    trials[name].append(row)
            med = {
                tag: {
                    field: float(np.median([r[field] for r in rows]))
                    for field in rows[0]
                }
                for tag, rows in trials.items()
            }
            for tag, v in med.items():
                v["vs_base"] = v["total_ms"] / med["base"]["total_ms"] - 1
                print(
                    k,
                    tag,
                    round(v["total_ms"], 3),
                    round(v["vs_base"] * 100, 2),
                    "%",
                    flush=True,
                )
            out[k] = {
                "files": len(data),
                "windows": sum(len(x) - 1 for x in data),
                "ids": chosen.tolist(),
                "medians": med,
                "raw": trials,
            }
    dump(R / "timings.json", out)


if __name__ == "__main__":
    main()
