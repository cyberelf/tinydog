"""Read the ground truth only after verifying all prediction artifacts."""

import csv
import datetime
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from data import ROOT, R, load, read, rows, write
from download_eval import TARGET
from inference import config, digest
from metrics import report
from score_blind import SETS


def check():
    cfg = config()
    manifest = json.loads((R / "prediction_manifest.json").read_text())
    assert manifest["lock_sha256"] == digest(ROOT / "lock.json")
    for s in SETS:
        assert digest(R / (s + "_raw.npz")) == manifest["sets"][s]
    return cfg


def desed(data):
    with tarfile.open(TARGET, "r:gz") as archive:
        raw = archive.extractfile("metadata/eval/public.tsv").read().decode("utf-8-sig")
    events = defaultdict(list)
    seen = set()
    types = Counter()
    for r in csv.DictReader(io.StringIO(raw), delimiter="\t"):
        file = Path(r["filename"]).name
        seen.add(file)
        event = r["event_label"].lower()
        types[event] += 1
        if event == "dog":
            events[file].append((float(r["onset"]), float(r["offset"])))
    paths = data["paths"]
    offsets = data["offsets"]
    print("DESED", len(seen), "annotated files;", types, flush=True)
    excluded = set(json.loads((R / "desed_audit.json").read_text())["excluded"])
    assert types["dog"] and seen <= set(paths) | excluded

    def coverage(p, t):
        seg = sorted(
            (max(t, a), min(t + 1, b))
            for a, b in events[p]
            if min(t + 1, b) > max(t, a)
        )
        end = t
        total = 0
        for a, b in seg:
            total += max(0, b - max(end, a))
            end = max(end, b)
        return total

    sec = np.array([coverage(p, t / 16000) for p, t in zip(paths, offsets)])
    return (
        (sec > 0).astype(int),
        sec,
        np.array([p[:11] for p in paths]),
        {
            "annotated_files": len(seen),
            "files_without_events": len(set(paths) - seen),
            "events": types,
        },
    )


def clips(data):
    m = {r["token"]: r["source"] for r in read("household.csv")}
    parts = [m[p].split("/") for p in data["paths"]]
    assert all(q[1] in ("yes", "no") for q in parts)
    y = np.array([int(q[1] == "yes") for q in parts])
    return y, np.array([q[0] for q in parts])


def bootstrap(groups, y, pred):
    unique, g = np.unique(groups, return_inverse=True)
    counts = np.stack(
        [
            np.bincount(g, weights=v, minlength=len(unique))
            for v in ((y == 1) & pred, (y == 0) & pred, (y == 1) & ~pred)
        ],
        1,
    )
    rng = np.random.default_rng(4822)
    res = []
    for _ in range(40):
        chosen = rng.integers(len(unique), size=(100, len(unique)))
        res.append(counts[chosen].sum(1))
    tp, fp, fn = np.concatenate(res).T
    values = np.column_stack(
        [
            tp / np.maximum(tp + fp, 1),
            tp / np.maximum(tp + fn, 1),
            2 * tp / np.maximum(2 * tp + fp + fn, 1),
        ]
    )
    return values


def grade(name, cfg, data, y, sec, groups, mask, details):
    y = y[mask]
    groups = groups[mask]
    sec = sec[mask]
    paths = data["paths"][mask]
    offsets = data["offsets"][mask]
    result = {
        "files": len(set(paths)),
        "groups": len(set(groups)),
        "windows": len(y),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "details": details,
        "metrics": {},
    }
    fields = {
        "file": paths,
        "offset_samples": offsets,
        "group": groups,
        "y": y,
        "dog_seconds": sec,
    }
    resampled = {}
    for mode in ("context", "single"):
        if "v2_" + mode not in data:
            continue
        options = [("v1_" + mode, "published", cfg["reference"][mode]["threshold"])]
        options += [("v2_" + mode, op, t) for op, t in cfg[mode]["thresholds"].items()]
        for key, point, t in options:
            tag = key + "_" + point
            z = data[key][mask]
            pred = z >= t
            fields[key] = z
            fields[tag + "_hit"] = pred.astype(int)
            out = report(z, y, t)
            out["fp_per_1000_negatives"] = (
                1000 * out["fp"] / max(1, out["fp"] + out["tn"])
            )
            out["target_met"] = min(out["precision"], out["recall"]) >= 0.9
            if name.startswith("clips"):
                pass
            else:
                spans = {}
                for k, a, b in [
                    ("up_to_100ms", 0, 0.100001),
                    ("100_to_500ms", 0.100001, 0.500001),
                    ("over_500ms", 0.500001, 1.000001),
                ]:
                    part = (sec > a) & (sec <= b)
                    spans[k] = {
                        "windows": int(part.sum()),
                        "missed": int((part & ~pred).sum()),
                    }
                out["by_overlap"] = spans
                has_dog = set(paths[y == 1])
                out["fp_in_otherwise_negative_files"] = int(
                    sum(p not in has_dog for p in paths[(y == 0) & pred])
                )
                bs = bootstrap(groups, y, pred)
                resampled[tag] = bs
                out["group_bootstrap95"] = dict(
                    zip(
                        ["precision", "recall", "f1"],
                        np.quantile(bs, [0.025, 0.975], axis=0).T.tolist(),
                    )
                )
            result["metrics"][tag] = out
            print(
                f"{name:18} {tag:22} {out['precision']:.4f} {out['recall']:.4f} {out['f1']:.4f}  {out['tp']} {out['fp']} {out['fn']} {out['tn']}",
                flush=True,
            )
    if resampled:
        for mode in ("context", "single"):
            d = (
                resampled["v2_" + mode + "_recall90"]
                - resampled["v1_" + mode + "_published"]
            )
            result[mode + "_paired_delta95"] = dict(
                zip(
                    ["precision", "recall", "f1"],
                    np.quantile(d, [0.025, 0.975], axis=0).T.tolist(),
                )
            )
    with (R / (name + "_windows.csv")).open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(fields.keys())
        c.writerows(zip(*fields.values()))
    return result


def main():
    cfg = check()
    all_results = {}
    for s in SETS:
        data = dict(np.load(R / (s + "_raw.npz")))
        mask = np.ones(len(data["paths"]), bool)
        if s == "clips":
            y, splits = clips(data)
            for sub in ["test", "validation"]:
                k = "clips_" + sub
                all_results[k] = grade(
                    k,
                    cfg,
                    data,
                    y,
                    np.full(len(y), ""),
                    data["paths"],
                    splits == sub,
                    {},
                )
            continue
        if s == "desed":
            y, sec, groups, details = desed(data)
        else:
            sec = load(s, "time").sum(1) / 100
            y = (sec > 0).astype(int)
            records = rows(s)
            groups = np.array([r["group"] for r in records])
            assert list(data["paths"]) == [r["path"] for r in records]
            details = {}
        all_results[s] = grade(s, cfg, data, y, sec, groups, mask, details)
    write("metrics.json", all_results)
    write(
        "grading.json",
        {
            "graded_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "lock_sha256": digest(ROOT / "lock.json"),
            "prediction_manifest_sha256": digest(R / "prediction_manifest.json"),
            "metrics_sha256": digest(R / "metrics.json"),
        },
    )


if __name__ == "__main__":
    main()
