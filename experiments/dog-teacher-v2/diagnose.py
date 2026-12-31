"""Describe fixed decisions by audio characteristics. Does not fit or sweep a threshold."""

import csv
import io
import tarfile
from collections import defaultdict

import numpy as np
from data import R, load, write
from download_eval import TARGET


def main():
    events = defaultdict(list)
    with tarfile.open(TARGET, "r:gz") as f:
        raw = f.extractfile("metadata/eval/public.tsv").read().decode("utf-8-sig")
        for r in csv.DictReader(io.StringIO(raw), delimiter="\t"):
            if r["event_label"] != "Dog":
                events[r["filename"]].append(
                    (float(r["onset"]), float(r["offset"]), r["event_label"])
                )
    results = {}
    for name in ["test", "desed"]:
        d = list(csv.DictReader((R / (name + "_windows.csv")).open()))
        paths = np.array([r["file"] for r in d])
        p = np.array([r["v2_context_recall90_hit"] == "1" for r in d])
        prior = np.array([r["v1_context_published_hit"] == "1" for r in d])
        y = np.array([r["y"] == "1" for r in d])
        x = load(name, "pcm")
        level = 10 * np.log10(
            np.maximum(
                1e-10,
                np.concatenate(
                    [(x[j : j + 200] ** 2).mean(1) for j in range(0, len(x), 200)]
                ),
            )
        )

        def stats(m, y=y, p=p):
            n = int((m & y).sum())
            tp = int((m & y & p).sum())
            fp = int((m & ~y & p).sum())
            return {
                "positive": n,
                "detected": tp,
                "missed": n - tp,
                "negative": int((m & ~y).sum()),
                "false_positive": fp,
                "recall": tp / max(1, n),
            }

        a = {}
        for lo, hi in [(-120, -40), (-40, -30), (-30, -20), (-20, 1)]:
            a[f"{lo}_{hi}_dBFS"] = stats((level >= lo) & (level < hi))
        a["positive_level_median_dbfs"] = float(np.median(level[y]))
        a["negative_level_median_dbfs"] = float(np.median(level[~y]))
        a["omitted_whole_positive_files"] = len(set(paths[y]) - set(paths[y & p]))
        a["positive_files"] = len(set(paths[y]))
        a["v1_missed_v2_gained"] = int((y & ~prior & p).sum())
        a["v1_hit_v2_lost"] = int((y & prior & ~p).sum())
        a["v1_fp_v2_correct"] = int((~y & prior & ~p).sum())
        a["v1_correct_v2_fp"] = int((~y & ~prior & p).sum())
        if name == "desed":
            labels = []
            for r in d:
                t = int(r["offset_samples"]) / 16000
                labels.append(
                    {l for s, e, l in events[r["file"]] if min(e, t + 1) > max(s, t)}
                )
            speech = np.array(["Speech" in v for v in labels])
            other = np.array([bool(v) for v in labels])
            for k, m in [
                ("speech", speech),
                ("no_speech", ~speech),
                ("other_events", other),
                ("no_other_events", ~other),
            ]:
                a[k] = stats(m)
            a["fp_other_events"] = {
                l: int(sum((l in z) and b for z, b in zip(labels, ~y & p)))
                for l in sorted(set.union(*labels))
            }
        results[name] = a
        print(name, a, flush=True)
    write("diagnostics.json", results)


if __name__ == "__main__":
    main()
