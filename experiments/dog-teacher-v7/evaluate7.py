"""Join previously locked margins to evaluation labels and write an offline replay file."""

import csv, json, hashlib
from pathlib import Path
import numpy as np
from audio4 import R
from branch import cat_guard
from score import load, predict
from metrics import report

ROOT = Path(__file__).resolve().parent


def evaluate():
    c, models = load(".")
    for fname, digest in c["sources"].items():
        assert hashlib.sha256((ROOT / fname).read_bytes()).hexdigest() == digest
    seen = set(
        json.loads((R / "known_overlap.json").read_text())["shared_video_ids"]["fresh"]
    )
    assert len(seen) == 57
    for part in ("fresh", "test"):
        x = dict(np.load(part + "_x.npz"))
        n = x["paths"]
        guard = cat_guard(x["p"], n)
        out = predict(c, models, x["x"], x["q"], x["rescue"], guard)
        assert all(np.isfinite(v).all() for v in out.values())
        np.savez(part + "_pred.npz", paths=n, **out)
        truth = np.load(R / (part + "_truth.npz"))
        ref = np.load(R / (part + "_scores.npz"))
        assert np.array_equal(ref["paths"], n)
        y = truth["y"].astype(bool)
        g = ref["groups"]
        print(part, len(set(n)), len(set(g)), len(y), sum(y))
        for k, z in out.items():
            r = report(z, y, 0.0)
            print(
                k,
                *(round(r[t] * 100, 2) for t in ("precision", "recall", "f1")),
                r["fp"],
                r["fn"],
            )
        with (ROOT / "results" / (part + ".csv")).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["recording", "source", "frame", "known_overlap", "truth", *out])
            ids = {}
            groups = {}
            idx = {}
            for i, key in enumerate(n):
                clip = ids.setdefault(key, len(ids))
                group = groups.setdefault(g[i], len(groups))
                idx[key] = idx.get(key, -1) + 1
                w.writerow(
                    [
                        clip,
                        group,
                        idx[key],
                        int(part == "fresh" and key[1:12] in seen),
                        int(y[i]),
                        *[int(v[i] >= 0) for v in out.values()],
                    ]
                )


if __name__ == "__main__":
    evaluate()
