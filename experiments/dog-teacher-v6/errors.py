"""Per-source error counts after evaluation, for prioritizing new data collection."""

import csv

import numpy as np
from audio4 import R, dump, loadjson
from context import settings


def run():
    res = {}
    for k in ("fresh", "test"):
        first = dict(np.load(R / f"{k}_scores.npz"))
        scores = dict(np.load(R / f"{k}_second.npz"))
        t = dict(np.load(R / f"{k}_truth.npz"))
        shared = set(loadjson(R / "known_overlap.json")["shared_video_ids"][k])
        y = t["y"]
        b = scores["temporal"] >= settings()["temporal"]["cut"]
        names = first["paths"]
        cols = []
        for name in np.unique(names):
            m = names == name
            indices = np.flatnonzero(m)
            group = first["groups"][indices[0]]
            fp = int(sum(b[m] & ~y[m]))
            fn = int(sum(~b[m] & y[m]))
            tp = int(sum(b[m] & y[m]))
            cols.append(
                [
                    name,
                    group,
                    int(group in shared),
                    len(indices),
                    tp,
                    fp,
                    fn,
                    int((m & ~b & y & (t["seconds"] > 0.500000001)).sum()),
                    fp + fn,
                ]
            )
        with (R / f"{k}_by_file.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "file",
                    "source",
                    "known_external_overlap",
                    "windows",
                    "tp",
                    "fp",
                    "fn",
                    "miss_over_500ms",
                    "errors",
                ]
            )
            w.writerows(sorted(cols, key=lambda a: -a[-1]))
        d = np.array([q[4:] for q in cols])
        n = d[:, 0] + d[:, 2] > 0
        missed = n & (d[:, 0] == 0)
        res[k] = {
            "files_positive": int(n.sum()),
            "files_without_hit": int(missed.sum()),
            "fn_without_hit": int(d[missed, 2].sum()),
            "fn_top10_files": int(np.sort(d[:, 2])[-10:].sum()),
            "fp_top10_files": int(np.sort(d[:, 1])[-10:].sum()),
        }
    print(res)
    dump(R / "concentration.json", res)


if __name__ == "__main__":
    run()
