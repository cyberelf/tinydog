"""Development set error structure. Do not use on the deployment benchmarks."""

import json
import sys

import numpy as np
from cache11 import CACHE, index
from dense11 import combined as dense
from learning import DEV, ROOT, display, save, stats, training_truth
from sequence11 import combined as seq
from tables11 import layout


def score_inputs(part, extra=None):
    if part not in DEV:
        raise ValueError("dev only")
    b = CACHE / part
    y = training_truth(part)
    names = ["joint9", "wide8", "base8", "vocal8"]
    legacy = np.load(b / "legacy.npz")
    z = {k: 3.5 * legacy[k] for k in names}
    z["wide_margin"] = legacy["wide8_margin"]
    z["vocal_margin"] = legacy["vocal8_margin"]
    models = (
        [
            "context_room",
            "extend_room",
            "balanced_room",
            "seq_room_small",
            "seq_room_embed",
            "seq_room_wide",
            "seq_room_all",
            "dense_room_all",
            "dense_room_complete",
        ]
        if part == "cal"
        else [
            "tag_strong",
            "context_strong",
            "seq_strong_small",
            "seq_strong_embed",
            "seq_strong_all",
            "dense_strong_bare",
            "dense_strong_embed",
            "dense_strong_all",
            "dense_strong_complete",
        ]
    )
    for k in models + (extra or []):
        f = b / (k + ".npy")
        if not f.is_file():
            continue
        v = np.load(f)
        if k.startswith("seq_"):
            v = seq(v)
        elif k.startswith("dense_"):
            v = dense(v)
        z[k] = v
    a = b / ("event_room.npy" if part == "cal" else "event_strong.npy")
    if a.is_file():
        ev = np.load(a)
        z["event_peak"] = ev[:, 0]
        z["event_core"] = ev[:, 4]
    return y, z


def split_summary(y, v, g):
    fn = y & ~v
    fp = ~y & v
    n = []
    for k in (False, True):
        a = (np.maximum.reduceat(y, np.flatnonzero(np.r_[True, g[1:] != g[:-1]])) == k)[
            g
        ]
        n.append([int((fp & a).sum()), int((fn & a).sum())])
    nfp, nfn = int(fp.sum()), int(fn.sum())
    return dict(
        errors=nfp + nfn,
        fp=nfp,
        fn=nfn,
        fp_in_negative=n[0][0],
        affected_files=len(np.unique(g[fp | fn])),
    )


def analyze(part, extra=None):
    files = index(part)["files"]
    g = layout(files)[0]
    y, z = score_inputs(part, extra)
    selected = []
    values = {}
    metrics = {}
    flags = []
    for k, v in z.items():
        d = stats(v, y)
        display(k, d)
        metrics[k] = d
        use = ("joint9", "wide8") if part == "cal" else ("vocal8",)
        if k in use or k not in (
            "joint9",
            "wide8",
            "base8",
            "vocal8",
            "wide_margin",
            "vocal_margin",
        ):
            centered = v - (0 if k in use else d["cut"])
            values[k] = centered
            selected.append(k)
            flags.append(centered >= 0)
    old = flags[0]
    errors = {k: split_summary(y, v, g) for k, v in zip(selected, flags, strict=True)}
    count = np.sum(flags, axis=0)
    right = np.where(y, count, len(flags) - count)
    impossible = split_summary(y, np.where(right, y, ~y), g)
    print("shared", impossible, flush=True)
    d = stats(np.mean([np.clip(x, -5, 5) for x in values.values()], 0), y)
    display("equal", d)
    agg = dict(
        order=selected,
        stats=metrics,
        errors=errors,
        unanimous_errors=impossible,
        equal_on_dev=d,
    )
    details = json.loads((CACHE / part / "supervision.json").read_text())
    hits = np.add.reduceat(
        (right == 0).astype(int), np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    )
    for i in np.argsort(hits)[::-1][:10]:
        ix = g == i
        print(
            part,
            int(i),
            "same errors",
            hits[i],
            "true",
            sum(y[ix]),
            "base",
            sum(old[ix]),
            "of",
            sum(ix),
            ",".join(k for k, v in details[i].items() if v and k != "source"),
        )
    save(agg, ROOT / "results" / ("development_" + part + ".json"))
    return agg


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
