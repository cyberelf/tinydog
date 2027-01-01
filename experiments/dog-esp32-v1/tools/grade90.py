"""Locked historical replay, fixed-threshold grading and grouped errors."""

import csv
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from freeze90 import NAMES, check
from score90 import T, counts, final, input_features, load, numbers, params

E = Path(os.environ["E"])
LEGACY = Path(os.environ["P"]).parent
C = Path(os.environ["C"])
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(E / "dog-teacher-v102"))
import event102 as events


def targets(p):
    if p in ("test", "fresh"):
        info = np.load(T / f"{p}_layout.npz")
        original = json.loads((LEGACY / f"dog-teacher-v10/local/{p}.json").read_text())
        assert np.array_equal(info["lens"], [r["samples"] for r in original])
        ref = [events.clipped(row) for row in original]
        y = np.load(LEGACY / f"dog-cascade-v1/results/{p}_truth.npz")["y"].astype(bool)
    else:
        info = np.load(T / f"{p}_labels.npz")
        y = info["y"][:, 0].astype(bool)
        truth = (
            json.loads((C.parent / "local72/events.json").read_text())
            if p == "anonymous72"
            else [
                v["broad"] for v in json.loads((C / p / "supervision.json").read_text())
            ]
        )
        ref = [
            events.clipped({"samples": n, "reference": truth[i]})
            for i, n in zip(np.unique(info["ids"]), info["lens"], strict=True)
        ]
    ids, groups = info["ids"].astype("i"), info["groups"].astype("i")
    starts = np.flatnonzero(np.r_[True, np.diff(ids) != 0])
    assert len(starts) == len(ref)
    lens = info["lens"]
    ends = np.r_[starts[1:], len(y)]
    gold = np.array(
        [
            any(s < b and s + 1 > a for a, b in r)
            for r, lo, hi in zip(ref, starts, ends)
            for s in np.arange(hi - lo) / 2
        ]
    )
    assert np.array_equal(gold, y)
    return y, ids, groups, starts, ends, ref, lens


def event_metrics(z, starts, ends, ref, lens):
    rows = []
    for lo, hi, r, n in zip(starts, ends, ref, lens, strict=True):
        duration = n / 16000
        t = np.minimum(duration, np.arange(hi - lo) / 2 + 1)
        rows.append(events.count_file(r, duration, events.alarms(t, z[lo:hi])))
    out = events.summarize(rows)
    return {
        k: out[k]
        for k in [
            "episodes",
            "alarms",
            "matched",
            "fast",
            "empty_alarms",
            "empty_seconds",
        ]
    }


def score_c(name, p, ids, emb, cuts):
    lib = ctypes.CDLL(str(T / f"{name}_host.so"))
    lib.evaluate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.evaluate.restype = None
    scores = np.empty(len(ids), "f")
    assert ids.flags.c_contiguous and emb.flags.c_contiguous and emb.dtype == "i1"
    lib.evaluate(ids.ctypes.data, emb.ctypes.data, len(ids), scores.ctypes.data)
    x = input_features(emb, ids, load(name)["past"])
    py = final(x, params(name))
    assert np.isfinite(scores).all()
    error = float(np.abs(scores - py).max())
    assert error < 5.0e-5, error
    for t in cuts.values():
        assert np.array_equal(scores >= t, py >= t)
    np.save(T / f"{name}_scores_{p}.npy", scores)
    return scores, error


def ceiling(z, y):
    # Diagnostic only. No threshold obtained here is deployed.
    need = (9 * int(y.sum()) + 9) // 10
    boundary = np.sort(z[y])[-need]
    forced = int(np.sum(z[~y] >= boundary))
    return {
        "needed_tp": need,
        "unavoidable_fp": forced,
        "max_fp_all_tp": int(y.sum()) // 9,
    }


def parts(key):
    return {"home": ["cal", "fresh", "anonymous72"], "voice": ["valid", "test"]}.get(
        key, ["valid", "cal", "fresh", "test", "anonymous72"]
    )


def make(names=NAMES):
    frozen = load("frozen")
    rows = []
    out = {}
    assert set(frozen["models"]) == set(names)
    for key, name in names.items():
        r = frozen["models"][key]
        check(name, r)
        assert r["name"] == name
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-ffp-contract=off",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Werror",
                "-Wextra",
                "-I" + str(T / name),
                "-I" + str(SRC.parent / "esp32" / "main"),
                str(SRC / "host.cc"),
                "-o",
                str(T / f"{name}_host.so"),
            ],
            check=True,
        )
        out[key] = {}
        for p in parts(key):
            y, ids, g, s, e, ref, lens = targets(p)
            frozen_emb = np.load(T / f"{name}_{p}_emb.npz")
            assert frozen_emb["sha"].item() == r["sha256"][name + ".tflite"]
            cuts = {
                "common": r["common"],
                "preset": r["cuts"]["valid" if p in ("valid", "test") else "cal"],
            }
            z, gap = score_c(name, p, ids, frozen_emb["emb"], cuts)
            stat = {
                "samples": len(s),
                "windows": len(z),
                "positive": int(y.sum()),
                "groups": len(np.unique(g)),
                "error": gap,
                "ceiling": ceiling(z, y),
            }
            for kind, t in cuts.items():
                m = z >= t
                assert len(y) == len(m)
                q = counts(y, m)
                if p in ("valid", "cal"):
                    assert q == r["metrics"][p][kind]
                stat[kind] = {
                    "windows": q,
                    "files": counts(
                        np.maximum.reduceat(y, s), np.maximum.reduceat(m, s)
                    ),
                    "alarm": event_metrics(m, s, e, ref, lens),
                }
                _, groups = np.unique(g, return_inverse=True)
                table = np.array(
                    [
                        np.bincount(groups[x], minlength=groups.max() + 1)
                        for x in [y & m, ~y & m, y & ~m, ~y & ~m]
                    ]
                ).T
                for i, row in enumerate(table):
                    rows.append([key, p, kind, i, *map(int, row)])
            print(
                key,
                p,
                "common",
                numbers(stat["common"]["windows"]),
                "preset",
                numbers(stat["preset"]["windows"]),
                stat["ceiling"],
                flush=True,
            )
            out[key][p] = stat
    (T / "report.json").write_text(json.dumps(out, indent=2))
    with (T / "groups.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "split", "mode", "group", "tp", "fp", "fn", "tn"])
        w.writerows(rows)


if __name__ == "__main__":
    make()
