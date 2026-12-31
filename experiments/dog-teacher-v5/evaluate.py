"""Join reference labels AFTER score generation. --check verifies the sealed, offline run."""

import argparse
import csv
from datetime import UTC, datetime

import numpy as np
from audio4 import ROOT, SR, R, digest, dump, loadjson
from choose5 import combine
from inference import configuration
from metrics import curve, report
from prep import anno, coverage, metadata
from score5 import old
from targets import refs

PARTS = ("valid", "test", "fresh")
COLUMNS = ("precision", "recall", "f1")

DETAIL = (
    "v4_standard",
    "v4_fusion",
    "plain",
    "fixed",
    "tune",
    "home",
    "clean",
    "tuned_mix",
    "joint",
    "primary",
)
OLD = ("v2_context", "v3_context", "v4_standard", "v4_fusion")


def ground(part):
    y, seconds, _ = refs(part)
    d = metadata(part)
    ids = d["ix"][:, 0]
    truth = {
        "y": y,
        "seconds": seconds,
        "paths": d["paths"][ids],
        "groups": d["group"][ids],
        "offsets": d["ix"][:, 2],
    }
    if part != "fresh":
        ev = anno(part, ("dog_noise",))
        from pathlib import Path

        truth["dog_noise"] = np.array(
            [
                coverage(ev[Path(p).name], t / SR)[0] > 0
                for p, t in zip(truth["paths"], truth["offsets"])
            ]
        )
    if part == "fresh":
        for tag in ("Cat", "Speech"):
            ev = anno(part, (tag,))
            truth[tag.lower()] = np.array(
                [
                    coverage(ev[path], t / SR)[0] > 0
                    for path, t in zip(truth["paths"], truth["offsets"])
                ]
            )
    return truth


def candidates(cfg, raw, prior):
    for key, cut in loadjson(R / "prior.json")["thresholds"].items():
        yield key, prior[key], cut
    for key, choice in {
        **cfg["singles"],
        **cfg["controls"],
        "primary": cfg["primary"],
    }.items():
        z = combine(choice, raw)
        yield key, z, choice["threshold"]
        if key == "primary":
            for op, entry in choice["extra"].items():
                yield op, z, entry["threshold"]


def near(t):
    y = t["y"]
    link = (np.diff(t["offsets"]) == SR // 2) & (t["paths"][1:] == t["paths"][:-1])
    return np.r_[False, link & y[:-1]] | np.r_[link & y[1:], False]


def windows(part, truth, cols):
    fields = {
        "path": truth["paths"],
        "group": truth["groups"],
        "start_s": truth["offsets"] / SR,
        "dog": truth["y"].astype(int),
        "dog_s": np.round(truth["seconds"], 8),
        "adjacent_positive": near(truth).astype(int),
    }
    for k in ["cat", "speech", "dog_noise"]:
        if k in truth:
            fields[k] = truth[k].astype(int)
    fields.update(cols)
    with (R / (part + "_windows.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.keys())
        w.writerows(zip(*fields.values()))


def summarize(name, z, t, truth):
    y = truth["y"]
    seconds = truth["seconds"]
    pred = z >= t
    m = report(z, y, t)
    _, p, r, _ = curve(z, y)
    m["ap"] = float(p @ np.diff(np.r_[0, r]))
    m["target_met"] = min(m["recall"], m["precision"]) >= 0.95
    m["fp_per_1000_negatives"] = 1000 * m["fp"] / int((~y).sum())
    m["duration"] = {}
    for key, mask in [
        ("short", seconds <= 0.1),
        ("medium", (seconds > 0.1) & (seconds <= 0.5)),
        ("long", seconds > 0.5),
    ]:
        ids = y & mask
        n = int(ids.sum())
        hits = int((ids & pred).sum())
        m["duration"][key] = {
            "total": n,
            "tp": hits,
            "fn": n - hits,
            "recall": hits / n,
        }
    a = near(truth)
    for label, mask in [("near_fp", ~y & a), ("other_fp", ~y & ~a)]:
        m[label] = {
            "total": int(mask.sum()),
            "fp": int((mask & pred).sum()),
            "rate": float(pred[mask].mean()),
        }
    if "dog_noise" in truth:
        mask = truth["dog_noise"] & y
        m["dog_noise"] = {
            "total": int(mask.sum()),
            "tp": int((mask & pred).sum()),
            "recall": float(pred[mask].mean()),
        }
    if "cat" in truth:
        for key, ids in (
            ("cat_without_dog", truth["cat"] & ~y),
            ("dog_with_speech", truth["speech"] & y),
            ("dog_no_speech", ~truth["speech"] & y),
        ):
            m[key] = {
                "total": int(ids.sum()),
                "predicted_dog": int((pred & ids).sum()),
                "rate": float(pred[ids].mean()),
            }
    return m


def resample(y, pred, group):
    groups, ix = np.unique(group, return_inverse=True)
    counts = np.stack(
        [np.bincount(ix, weights=v) for v in [pred & y, pred & ~y, ~pred & y]], 1
    )
    rng = np.random.default_rng(9351)
    chunks = []
    for _ in range(40):
        draw = rng.integers(len(groups), size=(100, len(groups)))
        chunks.append(counts[draw].sum(1))
    tp, fp, fn = np.concatenate(chunks).T
    return np.column_stack(
        [
            tp / np.maximum(tp + fp, 1),
            tp / np.maximum(tp + fn, 1),
            2 * tp / np.maximum(2 * tp + fp + fn, 1),
        ]
    )


def ci(x):
    return dict(zip(COLUMNS, np.quantile(x, [0.025, 0.975], axis=0).T.tolist()))


def evaluate(part, truth, cfg, check):
    with np.load(R / (part + "_scores.npz")) as data:
        raw = dict(data)
    prior = old(part)
    for k in ("paths", "offsets"):
        np.testing.assert_array_equal(truth[k], prior[k])
    if part != "valid":
        for k in ("paths", "offsets", "groups"):
            np.testing.assert_array_equal(truth[k], raw[k])

    y = truth["y"]
    np.testing.assert_array_equal(y, truth["seconds"] > 0)
    result = {
        "files": len(set(truth["paths"])),
        "groups": len(set(truth["groups"])),
        "windows": len(y),
        "positive": int(y.sum()),
        "negative": int((~y).sum()),
        "metrics": {},
        "paired_delta": {},
    }
    for k in ("files", "windows", "groups"):
        assert result[k] == loadjson(R / "audit.json")[part][k]
    draws = {}
    cols = {}
    for k, z, t in candidates(cfg, raw, prior):
        assert np.isfinite(z).all() and len(z) == len(y)
        m = result["metrics"][k] = summarize(k, z, t, truth)
        if part == "valid" and k == "primary":
            for a in ["tp", "fp", "fn", "tn"]:
                assert m[a] == cfg[k]["valid"][a]
        if k in DETAIL:
            cols[k + "_score"] = z
            cols[k + "_dog"] = (z >= t).astype(int)
            assert np.array_equal(z >= t, z.astype(float) >= t)
            draws[k] = resample(y, z >= t, truth["groups"])
            m["ci95"] = ci(draws[k])
        print(
            part,
            k,
            *(round(100 * m[u], 2) for u in COLUMNS),
            m["tp"],
            m["fp"],
            m["fn"],
            m["duration"]["short"]["tp"],
            flush=True,
        )
    if not check:
        windows(part, truth, cols)
    for a, b in [("primary", k) for k in DETAIL if k != "primary"] + [
        ("tune", "fixed"),
        ("fixed", "plain"),
        ("tune", "plain"),
    ]:
        result["paired_delta"][a + "_minus_" + b] = {
            "ci95": ci(draws[a] - draws[b]),
            "delta": {
                m: result["metrics"][a][m] - result["metrics"][b][m] for m in COLUMNS
            },
        }
    return result


def run(check):
    cfg = configuration(True)
    sealed = loadjson(R / "predictions.json")
    assert (
        sealed["selection"] == digest(ROOT / "selection.json")
        and sealed["sealed_utc"] >= cfg["frozen_utc"]
    )
    for part in PARTS:
        assert sealed["scores"][part] == digest(R / (part + "_scores.npz"))
    record = R / "graded.json"
    if check:
        meta = loadjson(record)
        assert meta["graded_utc"] >= sealed["sealed_utc"]
        for key, h in meta["hashes"].items():
            assert digest(R / key) == h, key
    elif record.exists():
        raise FileExistsError(
            "Already graded. Use --check to verify the published run."
        )
    final = {}
    for part in PARTS:
        dest = R / (part + "_truth.npz")
        if check:
            with np.load(dest) as data:
                truth = dict(data)
        else:
            truth = ground(part)
            np.savez_compressed(dest, **truth)
        final[part] = evaluate(part, truth, cfg, check)
    if check:
        expected = loadjson(R / "metrics.json")

        def compare(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, (float, list)):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
            else:
                assert a == b

        compare(final, expected)
        print("Offline metrics and all paired intervals verified.")
    else:
        dump(R / "metrics.json", final)
        files = (
            [
                "predictions.json",
                "metrics.json",
                "search.json",
                "audit.json",
            ]
            + [q + "_truth.npz" for q in PARTS]
            + [q + "_windows.csv" for q in PARTS]
        )
        dump(
            record,
            {
                "graded_utc": datetime.now(UTC).isoformat(),
                "hashes": {p: digest(R / p) for p in files},
            },
            True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
