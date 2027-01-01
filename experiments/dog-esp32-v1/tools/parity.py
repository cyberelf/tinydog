"""Check representative positives and backgrounds using the Micro runtime and current frontend."""

import json
import subprocess

import numpy as np
from contrast import normalize
from score90 import T, load

out = {}
for key, frozen in load("frozen")["models"].items():
    name = frozen["name"]
    cfg = load(name + "_io")
    spec = load(name)
    lookup = np.array(cfg["table"], "i1")
    rows = {}
    for p in ["valid", "cal"]:
        x = np.load(T / f"{p}.npy", mmap_mode="r")
        d = np.load(T / f"{p}_labels.npz")
        starts = np.flatnonzero(np.r_[True, np.diff(d["ids"]) != 0])
        y = d["y"][:, 0].astype(bool)
        z = np.load(T / f"{name}_{p}_emb.npz")["emb"]
        ends = np.r_[starts[1:], len(z)]
        sel = np.maximum.reduceat(y, starts)
        n = k = gap = mismatch = 0
        for ix in np.r_[np.flatnonzero(sel)[:5], np.flatnonzero(~sel)[:5]]:
            a, b = starts[ix], min(starts[ix] + 10, ends[ix])
            halves = np.concatenate([x[a, None, :48, :], x[a:b, 48:, :]])
            if spec.get("planes") == 2:
                halves = normalize(halves)
            c = lookup[halves.astype("i") + 128]
            r = subprocess.run(
                [
                    str(T / "micro"),
                    str(T / name / "dog.tflite"),
                    str(spec.get("persistent_kib", 60) * 1024),
                    str(spec.get("work_kib", 104) * 1024),
                ],
                input=c.tobytes(),
                capture_output=True,
                check=True,
            )
            v = np.frombuffer(r.stdout, "i1").reshape(-1, 6, spec["hidden"])[1:]
            diff = abs(v.astype("i") - z[a:b].astype("i"))
            gap = max(gap, int(diff.max()))
            mismatch += int(np.sum(diff != 0))
            n += len(diff)
            k += int(y[a:b].sum())
        rows[p] = {
            "files": 10,
            "windows": n,
            "positives": k,
            "vcodes": n * 6 * spec["hidden"],
            "mismatches": mismatch,
            "max_lsb": gap,
        }
        print(key, p, rows[p], flush=True)
    out[key] = rows
(T / "parity.json").write_text(json.dumps(out, indent=2))
