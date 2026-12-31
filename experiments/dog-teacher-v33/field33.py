"""Signed time-to-boundary field and an independently checked one-second mask."""

import argparse
from pathlib import Path

import numpy as np
from cache11 import CACHE
from cells25 import layout, target
from clean14 import usable
from learn13 import refs, truth
from learning import save
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TRAIN = ["strong", "room", "animal", "extra"]
DEV = ["cal", "valid"]
PARTS = {"b33": ["strong"], "w33": ["room"], "w33more": ["room", "animal", "extra"]}
# Signed margin in seconds. 0 means an endpoint touches the window.
GRID = np.array(
    [
        -1.8,
        -1.2,
        -0.85,
        -0.65,
        -0.5,
        -0.36,
        -0.25,
        -0.17,
        -0.10,
        -0.055,
        -0.025,
        0.0,
        0.025,
        0.055,
        0.10,
        0.17,
        0.25,
        0.36,
        0.45,
        0.50,
        0.55,
        0.65,
        0.8,
        1.0,
        1.3,
        1.8,
    ],
    dtype="f",
)
MID = int(np.flatnonzero(GRID == 0)[0])


def margin(t, events):
    result = np.full(len(t), -np.inf)
    for a, b in events:
        if b <= a:
            raise ValueError("invalid span")
        result = np.maximum(result, np.minimum(t - a, b - t) + 0.5)
    # Endpoint equality must never become a positive through floating point drift.
    result[np.abs(result) < 1.0e-9] = 0.0
    return result


def combine(events):
    out = []
    for a, b in sorted(events):
        if out and a - out[-1][1] < 0.15 - 1.0e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def change(events, limit, mode):
    out = []
    for a, b in events:
        if b - a < 0.25 and mode == "remove":
            continue
        if b - a < 0.25 and mode == "extend":
            a = max(0.0, min(0.5 * (a + b) - 0.125, limit - 0.25))
            b = min(limit, a + 0.25)
        out.append([a, b])
    return out


def create(p):
    if p not in TRAIN + DEV:
        raise ValueError("only training and development")
    _files, n, lengths, _start = layout(p)
    raw = refs(p)
    keep = usable(p)
    records = []
    data = []
    whole = []
    joined = []
    events = short = 0
    diffs = [0, 0]
    pos_files = 0
    for j, (count, z) in enumerate(zip(lengths, raw, strict=True)):
        src = z["broad"]
        t = np.arange(count) / 10.0
        centers = t + 0.5
        score = margin(centers, src)
        # One training label for each sliding 1 s interval at a 100 ms stride.
        ok = (np.arange(count) + 10) * 1600 <= n[j]
        ok[0] = True
        y = wins(src, n[j])
        aligned = (score > 0.0)[::5][ok[::5]]
        if not np.array_equal(aligned, y):
            raise ValueError((p, j, "signed distance"))
        if not np.array_equal(score > 0.0, margin(centers, combine(src)) > 0.0):
            raise ValueError("filling a short gap should leave the 1 s grid unchanged")
        whole.append(y)
        joined.append(aligned)
        if keep[j]:
            if src:
                pos_files += 1
            events += len(src)
            short += sum(b - a < 0.25 for a, b in src)
            records.append(score[::5][ok[::5]])
        if p in TRAIN:
            alt = []
            for k, policy in enumerate(["extend", "remove"]):
                v = margin(centers, change(src, n[j] / 16000.0, policy))
                alt.append(v)
                if keep[j]:
                    diffs[k] += int(np.count_nonzero((v > 0.0)[::5][ok[::5]] != y))
            # Quantized distance plus exact target. Only timing annotation changes in
            # two named training ablations. All evaluation uses the original labels.
            data.append(np.column_stack([np.clip(v, -2.5, 2.5) for v in [score, *alt]]))
    if not np.array_equal(np.concatenate(whole), truth(p)) or not np.array_equal(
        np.concatenate(joined), truth(p)
    ):
        raise ValueError("grid not verified")
    v = np.concatenate(records)
    row = {
        "files": int(keep.sum()),
        "positive_files": pos_files,
        "intervals": events,
        "short_intervals": int(short),
        "windows": len(v),
        "positive": int((v > 0.0).sum()),
        "merge_changes": 0,
        "near": {
            str(ms): [
                int(((v > 0) & (v <= ms / 1000.0 + 1.0e-8)).sum()),
                int(((v <= 0) & (v >= -ms / 1000.0 - 1.0e-8)).sum()),
            ]
            for ms in [25, 50, 100, 150, 250]
        },
    }
    if p in TRAIN:
        scores = np.concatenate(data).astype("f")
        if not np.array_equal(scores[:, 0] > 0, target(p)[:, 2] > 0):
            raise ValueError("dense mismatch")
        np.save(CACHE / p / "field33.npy", scores)
        row["extension_changes"], row["removal_changes"] = diffs
    save(row, RES / (p + "_field33.json"))
    print(p, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=TRAIN + DEV)
    for p in parser.parse_args().parts:
        create(p)
