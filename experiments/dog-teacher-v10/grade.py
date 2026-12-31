"""Run only after predict.py has written both sets of output, without access to annotations."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from event_metrics import aggregate, per_clip
from events import merge
from frames import CACHE, ROOT, SR
from freeze import sha, verify
from legacy_peaks import cut_peaks
from prep import anno
from targets import wins

RESULT = ROOT / "results"


def fragmentation(left, right):
    return sum(sum(min(b, d) > max(a, c) + 1e-8 for c, d in right) > 1 for a, b in left)


def grade(part, v6, v8):
    home = part == "fresh"
    previous = "joint9" if home else "vocal8"
    result = json.loads((CACHE / part / "predictions.json").read_text())
    old = v8 / "results"
    with (old / f"{part}.csv").open() as f:
        rows = list(csv.DictReader(f))
    exclude = (
        set(json.loads((old / "excluded_recordings.json").read_text()))
        if home
        else set()
    )
    y6 = np.load(v6 / "results" / f"{part}_truth.npz")["y"].reshape(-1).astype(bool)
    with np.load(v6 / "results" / f"{part}_scores.npz") as z:
        names = z["paths"]
        offsets = z["offsets"]
        groups = z["groups"]
    assert len(rows) == len(y6) == len(names)
    labels = anno(part)
    if home:
        pcm = np.memmap(CACHE / part / "pcm.bin", dtype="f", mode="r").reshape(
            -1, 160000
        )
        assert len(pcm) == len(result)
    ix = 0
    output = []
    detail = []
    grouping = {}
    for idx, (name, n, predictions) in enumerate(result):
        ref = sorted(labels[Path(name).name])
        gold = wins(ref, n)
        sl = slice(ix, ix + len(gold))
        assert np.all(names[sl] == name) and np.array_equal(
            offsets[sl], 8000 * np.arange(len(gold))
        )
        r = rows[sl]
        source = int(r[0]["source"])
        assert all(
            int(row["recording"]) == idx
            and int(row["frame"]) == i
            and int(row["source"]) == source
            for i, row in enumerate(r)
        )
        assert (
            len(set(groups[sl])) == 1
            and grouping.setdefault(groups[ix], source) == source
        )
        assert np.array_equal(
            [int(row["truth"]) for row in r], gold
        ) and np.array_equal(y6[sl], gold), (name, idx)
        prev = np.array([bool(int(row[previous])) for row in r])
        fired = [
            (0.5 * i, min(n / SR, 0.5 * i + 1)) for i in np.flatnonzero(prev).tolist()
        ]
        predictions[previous] = merge(fired, -1.0e-5)
        if home:
            peaks = cut_peaks(pcm[idx, :n])[2]
            predictions["grouped_peaks"] = merge(
                [(a, b) for a, b, t in peaks if any(l <= t < r for l, r in fired)], 0.25
            )
        for key, iv in predictions.items():
            assert all(0 <= a < b <= n / SR + 1.0e-8 for a, b in iv)
            assert all(x[1] <= y[0] for x, y in zip(iv, iv[1:]))
            counts = per_clip(n, ref, iv, prev if key == previous else None, gold)
            output.append(
                [
                    idx,
                    source,
                    int(idx in exclude),
                    key,
                    *counts,
                    fragmentation(ref, iv),
                    fragmentation(iv, ref),
                ]
            )
        detail.append(dict(idx=idx, samples=n, reference=ref, predictions=predictions))
        ix += len(gold)
    assert ix == len(rows) and len(set(grouping.values())) == len(grouping) == (
        997 if home else 84
    )
    names = [
        "recording",
        "source",
        "excluded",
        "model",
        "tp",
        "found",
        "positive",
        "match30",
        "events",
        "references",
        "match50",
        "events50",
        "references50",
        "hit_file",
        "positive_file",
        "negative_with_alert",
        "negative_alerts",
        "n_windows",
        "fragmented_refs",
        "joined_predictions",
    ]
    with (RESULT / f"{part}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(output)
    (ROOT / "local").mkdir(exist_ok=True)
    (ROOT / "local" / f"{part}.json").write_text(json.dumps(detail, allow_nan=False))
    return output


def summarize(rows):
    records = defaultdict(list)
    for i, source, excluded, name, *counts in rows:
        records[name].append(counts)
    return {
        k: {
            **aggregate(v),
            "fragmented_refs": sum(t[-2] for t in v),
            "joined_predictions": sum(t[-1] for t in v),
        }
        for k, v in records.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--v8", type=Path, required=True)
    args = parser.parse_args()
    verify()
    parts = ("fresh", "test")
    digests = {k: sha(CACHE / k / "predictions.json") for k in parts}
    (RESULT / "prediction_hashes.json").write_text(json.dumps(digests, indent=2) + "\n")
    results = {}
    for k in parts:
        rows = grade(k, args.v6, args.v8)
        results[k] = summarize(rows)
        if k == "fresh":
            results["no_known_overlap"] = summarize([r for r in rows if r[2] == 0])
            p = results[k]["grouped_peaks"]
            assert (p["events30"]["tp"], p["events50"]["tp"]) == (307, 226)
    for part, methods in results.items():
        print(
            part,
            "  window P R F1  event30 P R F1  event50 P R F1  missed files  negative files / alerts",
        )
        for name, u in methods.items():
            values = [
                m[k] * 100
                for m in (u["windows"], u["events30"], u["events50"])
                for k in ("precision", "recall", "f1")
            ]
            print(
                name,
                " ".join(f"{v:.2f}" for v in values),
                u["files_missed"],
                u["negative_files_with_alert"],
                u["alerts_in_negative_files"],
            )
    (RESULT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
