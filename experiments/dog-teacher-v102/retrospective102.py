"""Historical coverage and annotation statistics only. No simulated inference delay."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from event102 import GAP, EPS, clipped, counts, groups

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
sys.path.insert(
    0,
    str(
        next(
            p
            for p in [ROOT.parent / "dog-teacher-v88", ROOT.parent / "v88"]
            if p.is_dir()
        )
    ),
)
from check88 import read, reference


def pairs(ref, pred):
    # Ordered, disjoint episodes cannot cross. Require actual positive overlap,
    # not just a prediction in the silence between two calls.
    j = 0
    matches = 0
    for e in ref:
        for k in range(j, len(pred)):
            if pred[k][0][0] >= e[-1][1]:
                break
            if any(min(b, d) > max(a, c) + EPS for a, b in e for c, d in pred[k]):
                j = k + 1
                matches += 1
                break
    return matches


def decode(p):
    d = reference(p)
    z = {k: list(d["v12"]) for k in ["v12", *read("changes")[p]]}
    for k, flips in read("changes")[p].items():
        for i in flips:
            z[k][i] = 1 - z[k][i]
    return d, z


def analyze(rows, p):
    d, z = decode(p)
    refs = [clipped(r) for r in rows]
    duration = [r["samples"] / 16000 for r in rows]
    raw = [b - a for r in rows for a, b in r["reference"]]
    gaps = [c - b for r in refs for (a, b), (c, e) in zip(r, r[1:])]
    records = [len(v) > 0 for v in refs]
    detail = dict(
        files=len(rows),
        positive_files=sum(records),
        seconds=sum(duration),
        negative_seconds=sum(x for x, v in zip(duration, records) if not v),
        segments=len(raw),
        shorter_500ms=sum(t < 0.5 - EPS for t in raw),
        shorter_1s=sum(t < 1 - EPS for t in raw),
        median_ms=median(raw) * 1000,
        median_silence_ms=median(gaps) * 1000,
        truncated_ends=sum(
            b > stop + EPS
            for row, stop in zip(rows, duration)
            for a, b in row["reference"]
        ),
        starts_at_zero=sum(a == 0 for v in refs for a, b in v),
    )
    out = {}
    for gap in (0.5, 1.0, GAP, 2.0, 3.0):
        total = 0
        s = 0
        early = 0
        tail = 0
        hist = {k: [0, 0] for k in z}
        aligned_files = {k: [0, 0] for k in z}
        first_lengths = []
        blind = 0
        for i, (row, ref, stop) in enumerate(zip(rows, refs, duration, strict=True)):
            gt = groups(ref, gap)
            total += len(gt)
            early += sum(e[0][0] < 0.5 - EPS for e in gt)
            tail += sum(e[0][0] + 0.5 > stop + EPS for e in gt)
            first_lengths.extend(b - a for e in gt for a, b in e[:1])
            n = max(1, 1 + (row["samples"] - 16000) // 8000)
            w = [(0.5 * j, min(stop, 0.5 * j + 1)) for j in range(n)]
            truth = [int(any(min(b, v) > max(a, u) for a, b in ref)) for u, v in w]
            if (
                d["i"][s : s + n] != [i] * n
                or d["j"][s : s + n] != list(range(n))
                or d["y"][s : s + n] != truth
            ):
                raise ValueError("window mapping")
            blind += sum(
                not any(
                    q <= e[0][0] + 0.5 + EPS
                    and any(min(b, q) > max(a, u) for a, b in e)
                    for u, q in w
                )
                for e in gt
            )
            for k, v in z.items():
                flagged = [r for r, t in zip(w, v[s : s + n], strict=True) if t]
                pred = groups(flagged, gap)
                h = pairs(gt, pred)
                hist[k][0] += h
                hist[k][1] += len(pred)
                aligned_files[k][0] += int(h > 0)
                aligned_files[k][1] += int(bool(flagged))
            s += n
        if s != len(d["y"]):
            raise ValueError("window coverage")
        out[str(gap)] = dict(
            episodes=total,
            cold_start_under_500ms=early,
            end_under_500ms=tail,
            short_first=sum(x < 0.5 - EPS for x in first_lengths),
            old_grid_no_complete_output_by_500ms=blind,
            overlap_only={k: counts(a, b, total) for k, (a, b) in hist.items()},
            file_any_overlap={
                k: counts(a, b, sum(records)) for k, (a, b) in aligned_files.items()
            },
        )
    return dict(annotations=detail, merging=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10", type=Path, required=True)
    a = ap.parse_args()
    out = {}
    for p in ["fresh", "test"]:
        result = analyze(json.loads((a.v10 / "local" / (p + ".json")).read_text()), p)
        out[p] = result
        print(p, result["annotations"])
        for name, r in result["merging"].items():
            m = r["overlap_only"]["v87"]
            print(
                name,
                r["episodes"],
                r["old_grid_no_complete_output_by_500ms"],
                m["tp"],
                m["fp"],
                m["fn"],
                round(m["precision"], 4),
                round(m["recall"], 4),
            )
    RES.mkdir(exist_ok=True)
    (RES / "retrospective102.json").write_text(json.dumps(out, indent=2) + "\n")
