"""Join sealed predictions to interval annotations. Recheck offline with --check."""

import argparse
import csv
from pathlib import Path

import numpy as np
from audio4 import ROOT, SR, R, digest, dump, loadjson
from checks import utc
from metrics import curve, report
from prep import anno, coverage, metadata
from score import PARTS, verify_selection
from targets import refs

HISTORY = {
    "h1_tiny": "peak_dog",
    "h1_micro": "micro_dog",
    "h1_four": "four_dog",
    "h1_eight": "eight_dog",
    "h1_evo_eight": "evo_eight_dog",
    "h1_micro_home": "micro_home_dog",
    "v5": "v5",
}


def truth(part, inputs, previous):
    y, seconds, _ = refs(part)
    m = metadata(part)
    ix = m["ix"]
    assert np.array_equal(m["paths"][ix[:, 0]], inputs["paths"])
    assert np.array_equal(m["group"][ix[:, 0]], inputs["groups"])
    assert np.array_equal(ix[:, 2], inputs["offsets"])
    labels = {"y": y, "seconds": seconds}
    for tag in ("Cat", "Speech") if part == "fresh" else ("dog_noise",):
        ev = anno(part, (tag,))
        labels[tag.lower()] = np.array(
            [
                coverage(ev[Path(p).name], t / SR)[0] > 0
                for p, t in zip(inputs["paths"], inputs["offsets"])
            ]
        )
    if previous:
        # Historical controls are loaded only here, and only as hard decisions.
        with (previous / "results" / (part + "_windows.csv")).open() as h:
            old = list(csv.DictReader(h))
        assert np.array_equal([a["path"] for a in old], inputs["paths"])
        assert np.array_equal([a["group"] for a in old], inputs["groups"])
        assert np.array_equal(
            [int(float(a["start_s"]) * SR) for a in old], inputs["offsets"]
        )
        assert np.array_equal([int(a["dog"]) for a in old], y)
        assert np.allclose([float(a["dog_s"]) for a in old], seconds, atol=1e-7)
        for name, key in HISTORY.items():
            labels[name] = np.array([int(a[key]) for a in old], dtype="i")
            assert np.isin(labels[name], [0, 1]).all()
    return labels


def bootstrap(ix, y, preds):
    # One resampled unit is an entire channel (Barkopedia) or source video (DCASE).
    n = ix.max() + 1
    a = np.stack(
        [
            np.bincount(ix, weights=m, minlength=n)
            for p in preds
            for m in (p & y, p & ~y, ~p & y)
        ],
        axis=1,
    )
    rng = np.random.default_rng(31670)
    result = []
    for _ in range(40):
        sample = rng.integers(n, size=(100, n))
        weight = np.zeros((100, n), dtype="d")
        np.add.at(weight, (np.arange(100)[:, None], sample), 1)
        tp, fp, fn = (weight @ a).reshape(100, len(preds), 3).transpose(2, 0, 1)
        result.append(
            np.stack(
                [
                    tp / np.maximum(1, tp + fp),
                    tp / np.maximum(1, tp + fn),
                    2 * tp / np.maximum(1, 2 * tp + fp + fn),
                ],
                axis=2,
            )
        )
    return np.concatenate(result)


def interval(draw):
    values = np.percentile(draw, [2.5, 97.5], axis=0).T
    return dict(zip(("precision", "recall", "f1"), values.tolist()))


def summarize(z, cut, t, control=False):
    y = t["y"]
    p = z >= cut
    m = report(z, y, cut)
    if not control:
        _, prec, rec, _ = curve(z, y)
        m["ap"] = float(prec @ np.diff(np.r_[0, rec]))
    else:
        m.pop("threshold")
    m["fpr"] = m["fp"] / max(1, int((~y).sum()))
    s = t["seconds"]
    m["duration"] = {}
    for k, lo, hi in [("short", 0, 0.1), ("mid", 0.1, 0.5), ("long", 0.5, 1)]:
        chosen = y & (s > lo + 1e-8) & (s <= hi + 1e-8)
        m["duration"][k] = {
            "count": int(chosen.sum()),
            "tp": int(p[chosen].sum()),
            "recall": float(p[chosen].mean()),
        }
    assert sum(row["count"] for row in m["duration"].values()) == int(y.sum())
    for k in ("cat", "speech", "dog_noise"):
        if k not in t:
            continue
        chosen = t[k] & (y if k == "dog_noise" else ~y)
        m[k] = {
            "windows": int(chosen.sum()),
            "triggers": int(p[chosen].sum()),
            "rate": float(p[chosen].mean()),
        }
    return m


def describe(inputs, labels, meta, part, write):
    groups, ix = np.unique(inputs["groups"], return_inverse=True)
    y = labels["y"]
    summary = {
        "windows": len(y),
        "positive": int(y.sum()),
        "files": len(set(inputs["paths"])),
        "groups": len(groups),
    }
    columns = {
        "path": inputs["paths"],
        "start_s": inputs["offsets"] / SR,
        "group": inputs["groups"],
        "dog": y.astype(int),
        "dog_s": np.round(labels["seconds"], 8),
    }
    for field in ("speech", "cat", "dog_noise", *HISTORY):
        if field in labels:
            columns[field] = labels[field].astype(int)
    all_scores = {}
    pred = {}
    for name, entry in meta["programs"].items():
        z = inputs[name]
        columns[name + "_score"] = z
        for mode, key in [("", "threshold"), ("_home", "home_threshold")]:
            tag = name + mode
            cut = entry[key]
            all_scores[tag] = summarize(z, cut, labels)
            pred[tag] = z >= cut
            columns[tag + "_dog"] = pred[tag].astype(int)
            if part == "valid" and not mode:
                assert all(
                    all_scores[tag][k] == entry["valid"][k]
                    for k in ("tp", "fp", "fn", "tn")
                )
    for name in HISTORY:
        if name in labels:
            all_scores[name] = summarize(labels[name], 1, labels, True)
            pred[name] = labels[name] > 0
    draws = bootstrap(ix, y, list(pred.values()))
    reference = list(pred).index(meta["primary"])
    for i, (tag, m) in enumerate(all_scores.items()):
        m["ci95"] = interval(draws[:, i, :])
        m["delta_vs_primary_ci95"] = interval(draws[:, i, :] - draws[:, reference, :])
    for name in ("tiny", "micro", "four", "eight"):
        for mode in ("", "_home"):
            tag = name + mode
            m = all_scores[tag]
            for base in ("fixed_" + tag, "h1_" + tag):
                if base not in pred:
                    continue
                a = list(pred).index(tag)
                b = list(pred).index(base)
                m["vs_" + base] = {
                    "change": {
                        k: m[k] - all_scores[base][k]
                        for k in ("precision", "recall", "f1")
                    },
                    "ci95": interval(draws[:, a, :] - draws[:, b, :]),
                }
    if write:
        with (R / (part + "_windows.csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns)
            w.writerows(zip(*columns.values()))
    return dict(summary, metrics=all_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    meta = verify_selection()
    gate = loadjson(R / "predictions.json")
    assert gate["selection_sha256"] == digest(ROOT / "selection.json")
    assert gate["sealed_utc"] >= meta["frozen_utc"]
    results = {}
    for part in PARTS:
        path = R / (part + "_scores.npz")
        assert gate["parts"][part]["sha256"] == digest(path)
        data = dict(np.load(path))
        label_file = R / (part + "_truth.npz")
        if opts.check:
            labels = dict(np.load(label_file))
        else:
            labels = truth(part, data, opts.previous)
            np.savez_compressed(label_file, **labels)
        results[part] = describe(data, labels, meta, part, not opts.check)
        m = results[part]["metrics"][meta["primary"]]
        print(part, "primary", m["precision"], m["recall"], m["f1"])
    if opts.check:
        assert results == loadjson(R / "metrics.json")
        for name, h in loadjson(R / "graded.json")["sha256"].items():
            assert digest(R / name) == h
        print("Recomputed all metrics and 4000 paired resamples per split.")
    else:
        dump(R / "metrics.json", results)
        files = ["metrics.json", "predictions.json"] + [
            part + "_" + t for part in PARTS for t in ("truth.npz", "windows.csv")
        ]
        dump(
            R / "graded.json",
            {"graded_utc": utc(), "sha256": {name: digest(R / name) for name in files}},
        )


if __name__ == "__main__":
    main()
