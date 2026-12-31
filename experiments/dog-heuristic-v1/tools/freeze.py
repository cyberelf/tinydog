"""Freeze all C binaries, then the two deployment thresholds. No test audio or labels."""

import ctypes as c
import math
from pathlib import Path

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from dsp import ptr
from evolve import PROFILES
from export6 import FLAGS, PREFIX, build_host, command, measure, render, short
from metrics import choose
from prep import SR, anno, coverage
from prepare6 import index, pcm
from seeds import FRAME, frame_bank
from select6 import arithmetic_candidates, assess, probes, utc


def library(src, tag, feed=False):
    so = Path(tag + ".so").resolve()
    build_host(src, so, feed)
    lib = c.CDLL(str(so))
    lib.score_file.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_void_p]
    return lib


def stream(lib, x, idx):
    r = idx["right"]
    starts = np.flatnonzero(idx["offsets"] == 0)
    out = np.empty(len(r), dtype="i")
    decisions = np.empty(len(r), dtype="u1")
    for i, j in zip(starts, np.r_[starts[1:], len(r)]):
        raw = x[r[i] - 1 : r[j - 1] + 1]
        assert len(raw) == j - i + 1
        assert (
            lib.score_file(ptr(raw), len(raw), ptr(out[i:j]), ptr(decisions[i:j]))
            == j - i
        )
    return out, decisions


def cal_labels(idx):
    ev = anno("cal")
    return np.array(
        [coverage(ev[p], t / SR)[0] > 0 for p, t in zip(idx["paths"], idx["offsets"])]
    )


def probe_idx():
    n = len(probes())
    return {
        "right": np.arange(1, n * 2, 2, dtype="i"),
        "offsets": np.zeros(n, dtype="i"),
    }


def main():
    dest = ROOT / "selection.json"
    assert not dest.exists() and not (R / "predictions.json").exists()
    parameters = {}
    selected = {}
    candidates = {}
    histories = {}
    cidx = index("cal")
    cy = cal_labels(cidx)
    cx = pcm("cal")
    cal = {}
    for tier, budget in [("peak", 256), ("pico", 320)] + [
        (key, o[0]) for key, o in PROFILES.items()
    ]:
        scalar = tier in ("peak", "pico")
        if scalar:
            items = arithmetic_candidates(tier == "peak")
            histories[tier] = loadjson(
                "peak.json" if tier == "peak" else "arithmetic.json"
            )
        else:
            bank = np.load("pool_" + tier + ".npz")
            items = assess(tier)
            histories[tier] = loadjson("evolution_" + tier + ".json")
        candidates[tier] = items
        for evolved in [False] if scalar else [False, True]:
            if evolved and selected[tier]["kind"] == "evolved":
                continue
            tag = ("evo_" if evolved else "") + tier
            folder = ROOT / "generated" / tag
            for row in items:
                if any(row["probes"]) or (evolved and row["kind"] != "evolved"):
                    continue
                threshold = row["valid"]["threshold"]
                if scalar:
                    state = short(folder, threshold, row["gene"], tier == "peak")
                else:
                    rules = bank[row["id"]]
                    state = render(
                        folder,
                        threshold,
                        rules,
                        row["depth"],
                        row["bank"],
                        row["frames"],
                    )
                size = measure(folder)
                if size["bytes"] <= budget:
                    break
            else:
                raise ValueError(tag + " has no deployable program")
            lib = library(folder, "pre_" + tag)
            assert lib.state_bytes() == state
            silence, binary = stream(lib, probes().reshape(-1, 8000), probe_idx())
            assert binary.tolist() == row["probes"]
            cz, cb = stream(lib, cx, cidx)
            assert np.array_equal(cb, cz >= threshold)
            home = choose(cz, cy)
            # Keep the predefined eight negatives excluded at both operating points.
            home_cut = max(math.ceil(home["threshold"]), int(silence.max()) + 1)
            cal[tag] = cz
            if scalar:
                parameters[tag + "_gene"] = np.array(row["gene"], dtype="i")
            else:
                parameters[tag + "_window"] = rules
                if row["frames"]:
                    parameters[tag + "_frame"] = frame_bank(row["bank"])[
                        : row["frames"]
                    ]
            dump(
                folder / "esp32.json",
                dict(
                    size,
                    state_bytes=state,
                    input_bytes=16000,
                    object_sha256=digest(folder / "dog.o"),
                ),
            )
            (folder / "dog.o").unlink()
            (folder / "dog.su").unlink()
            selected[tag] = dict(
                row,
                limit=budget,
                bytes=size["bytes"],
                state_bytes=state,
                stack_upper=size["stack_upper"],
                frame_depth=FRAME[row["bank"]][0] if row.get("frames") else 0,
                threshold=threshold,
                home_threshold=home_cut,
                probe_scores=silence.tolist(),
                sha256={p.name: digest(p) for p in sorted(folder.iterdir())},
            )
            print(
                tag,
                row["id"],
                size["bytes"],
                state,
                size["stack_upper"],
                threshold,
                home_cut,
                round(row["valid"]["f1"], 4),
                flush=True,
            )
    dump(R / "candidates.json", candidates)
    dump(R / "evolution.json", histories)
    np.savez_compressed(R / "programs.npz", **parameters)
    np.savez_compressed(R / "calibration.npz", truth=cy, **cal)
    sha = {
        n: digest(ROOT / n)
        for n in [
            "results/candidates.json",
            "results/evolution.json",
            "results/programs.npz",
            "results/calibration.npz",
            "protocol.json",
            "results/audit.json",
        ]
    }
    primary = max(
        ("peak", "pico", "nano", "micro"), key=lambda t: selected[t]["utility"]
    )
    dump(
        dest,
        {
            "frozen_utc": utc(),
            "sha256": sha,
            "compiler": command([PREFIX + "gcc", "--version"], ROOT).splitlines()[0],
            "flags": ["-mdynconfig=.../xtensa_esp32.so", *FLAGS[1:]],
            "primary": primary,
            "criterion": "Among programs within budget passing synthetic checks, maximize .8 min(P,R) + .2 AP on Barkopedia validation. Threshold maximizes min(P,R), then F1. evo_ means evolution-only comparator. Primary uses <=1024 bytes.",
            "optional": "Home threshold uses only the disjoint DCASE training calibration partition with the same criterion and synthetic checks. It never selects a model.",
            "probes": [
                "zero",
                "DC 512",
                "DC -32768",
                "DC 32767",
                "single positive impulse at 6700",
                "440 Hz sine",
                "uniform noise, seed 612",
                "alternating int16 bounds",
            ],
            "programs": selected,
        },
        True,
    )


if __name__ == "__main__":
    main()
