"""Post-score reference audit. No other experiment script imports these secondary judgments."""

from collections import Counter
from pathlib import Path
import numpy as np
import csv, json
from compare_labels import get, key, rows
from truth8 import TYPES
from prep import anno, R
from metrics import report

ROOT = Path(__file__).resolve().parent


def audit():
    names = {r["path"] for r in rows("partitions.csv") if r["split"] == "fresh"}
    old = set(
        json.loads((R / "known_overlap.json").read_text())["shared_video_ids"]["fresh"]
    )
    ref = get(names)
    group = {}
    for part in ("train", "eval"):
        with open("audioset_" + part + "_strong.tsv") as f:
            all_ids = {line.split("\t")[0] for line in f}
        for name in names:
            if key(name) in all_ids:
                assert name not in group
                group[name] = part
    parts = {k: dict(np.load(k + "_pred.npz")) for k in ("test", "fresh")}
    y = {k: np.load(R / (k + "_truth.npz"))["y"].astype(bool) for k in parts}
    g = parts["fresh"]
    n = g["paths"]
    target = y["fresh"]
    match = np.isin(n, list(group))
    train = np.isin(n, [k for k in names if group.get(k) == "train" or k[1:12] in old])
    ids = [
        idx
        for idx, k in enumerate(dict.fromkeys(n))
        if group.get(k) == "train" or k[1:12] in old
    ]
    (ROOT / "results" / "excluded_recordings.json").write_text(json.dumps(ids) + "\n")
    hit = {}
    t = np.arange(len(n))
    start = (
        t - np.maximum.accumulate(np.where(np.r_[True, n[1:] != n[:-1]], t, 0))
    ) * 0.5
    for tag, types in [
        ("canine", TYPES),
        ("cat", {"Cat", "Meow", "Caterwaul", "Purr", "Hiss"}),
        ("pant", {"Pant"}),
    ]:
        hit[tag] = np.array(
            [
                any(t < b and a < t + 1 and c in types for a, b, c in ref.get(k, []))
                for t, k in zip(start, n, strict=True)
            ]
        )
    info = dict(
        strong=dict(Counter(group.values())),
        cp_also_in_strong_train=sum(
            group.get(k) == "train" and k[1:12] in old for k in names
        ),
        matched_windows=int(match.sum()),
        without_known_train_files=len(set(n[~train])),
        without_known_train_positives=int(target[~train].sum()),
        without_known_train_windows=int(sum(~train)),
        models={},
    )
    for model, z in g.items():
        if model == "paths":
            continue
        fp = (z >= 0) & ~target
        fn = (z < 0) & target

        def overlaps(m):
            return dict(
                windows=int(m.sum()),
                files=len(set(n[m])),
                matched=int((m & match).sum()),
                **{k: int((m & v).sum()) for k, v in hit.items()},
            )

        info["models"][model] = {
            "fp": overlaps(fp),
            "fn": overlaps(fn),
            "without_known_train": report(z[~train], target[~train], 0),
        }
    events = {part: anno(part) for part in ["cal", "fresh", "test"]}
    cal = {r["path"] for r in rows("partitions.csv") if r["split"] == "cal"}
    ref.update(get(cal))
    signal = {}
    quality = {}
    for part in ("fresh", "test", "cal"):
        with open(part + "_health.csv") as f:
            health = list(csv.DictReader(f))
        quality[part] = {}
        for condition, predicate in [
            ("long_zero", lambda r: int(r["zero"]) >= 16000),
            ("near_full_scale", lambda r: float(r["clip"]) >= 0.01),
            ("quiet", lambda r: float(r["max_rms"]) < 0.001),
        ]:
            affected = [r["path"] for r in health if predicate(r)]
            result = {"files": len(affected)}
            if part != "cal":
                for model in ("v6", "wide8", "vocal8"):
                    z = parts[part][model] >= 0
                    mask = np.isin(parts[part]["paths"], affected)
                    result[model] = {
                        "fp": int((z & ~y[part] & mask).sum()),
                        "fn": int((~z & y[part] & mask).sum()),
                    }
            quality[part][condition] = result
        signal.update({r["path"]: r for r in health})
    info["signal"] = quality

    def fmt(intervals):
        return " | ".join(f"{a:.3f}–{b:.3f}" for a, b in intervals)

    notes = list(csv.DictReader((ROOT / "audit" / "notes.csv").open()))
    for x in notes:
        k = x["path"]
        part = x["split"]
        row = signal[k]
        x.update(
            duration=round(int(row["samples"]) / 16000, 4),
            zero_run_s=round(int(row["zero"]) / 16000, 5),
            full_scale_pct=round(float(row["clip"]) * 100, 4),
            peak_window_dbfs=round(
                20 * np.log10(max(1.0e-10, float(row["max_rms"]))), 2
            ),
            dog_events_s=fmt(events[part][Path(k).name]),
            secondary=group.get(k, "train/dev" if part == "cal" else "unmatched"),
        )
        x["additional_events_s"] = " | ".join(
            f"{a:.3f}–{b:.3f} {v}"
            for a, b, v in ref.get(k, [])
            if v
            in TYPES
            | {
                "Cat",
                "Caterwaul",
                "Meow",
                "Snoring",
                "Groan",
                "Crying, sobbing",
                "Pant",
                "Purr",
            }
        )
        if part == "cal":
            continue
        mask = parts[part]["paths"] == k
        for tag, model in [
            ("v6", "v6"),
            ("v8", "wide8" if part == "fresh" else "vocal8"),
        ]:
            z = parts[part][model] >= 0
            for code, m in [
                ("tp", z & y[part]),
                ("fp", z & ~y[part]),
                ("fn", ~z & y[part]),
            ]:
                x[tag + "_" + code] = int((m & mask).sum())
    with (ROOT / "audit" / "review.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(notes[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(notes)
    (ROOT / "audit" / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["models"]["wide8"])


if __name__ == "__main__":
    audit()
