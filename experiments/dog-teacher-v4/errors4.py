"""Post-evaluation diagnostic, no threshold search. CSV offsets are times in seconds."""

import csv

import numpy as np
from audio4 import HOP, SR, R, dump, loadjson
from choose4 import combine
from score4 import lock


def main():
    cfg = lock()
    metrics = loadjson(R / "metrics.json")
    stats = {}
    for part in ("valid", "test", "fresh"):
        with np.load(R / (part + "_scores.npz")) as d:
            raw = dict(d)
        with np.load(R / (part + "_truth.npz")) as d:
            t = dict(d)
        y = t["y"]
        link = (t["paths"][1:] == t["paths"][:-1]) & (np.diff(t["offsets"]) == HOP)
        near = np.r_[False, link & y[:-1]] | np.r_[link & y[1:], False]
        fields = {
            "path": t["paths"],
            "group": t["groups"],
            "start_s": t["offsets"] / SR,
            "dog": y.astype(int),
            "dog_s": np.round(t["seconds"], 8),
            "neighbor_has_dog": near.astype(int),
        }
        for key in ("speech", "cat"):
            if key in t:
                fields[key] = t[key].astype(int)
        summary = stats[part] = {}
        for k in ("v2_context", "v3_context", "standard", "fusion"):
            ref = metrics[part]["metrics"][k]
            score = combine(cfg[k], raw) if k in ("standard", "fusion") else raw[k]
            hit = score >= ref["threshold"]
            fields[k + "_score"] = score
            fields[k + "_dog"] = hit.astype(int)
            fp = hit & ~y
            fn = ~hit & y
            assert int(fp.sum()) == ref["fp"] and int(fn.sum()) == ref["fn"]
            summary[k] = {
                "false_positives": int(fp.sum()),
                "fp_next_to_positive": int((fp & near).sum()),
                "fp_elsewhere": int((fp & ~near).sum()),
                "negative_next_to_positive": int((~y & near).sum()),
                "negative_elsewhere": int((~y & ~near).sum()),
                "misses": int(fn.sum()),
                "misses_up_to_half_second": int((fn & (t["seconds"] <= 0.5)).sum()),
            }
        with (R / (part + "_windows.csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields.keys())
            writer.writerows(zip(*fields.values()))
        print(part, summary["fusion"])
    dump(R / "error_analysis.json", stats)


if __name__ == "__main__":
    main()
