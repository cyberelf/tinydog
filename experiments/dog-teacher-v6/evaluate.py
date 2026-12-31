"""Evaluation only after both score archives are sealed. No parameters are learned here."""

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from audio4 import ROOT, SR, R, digest, dump, loadjson
from decision import MODES, clipview
from metrics import curve, report
from prep import anno, coverage


def verify():
    sealed = loadjson(R / "predictions.json")
    frozen = loadjson(R / "frozen.json")
    assert sealed["selection"] == frozen["selection"] == digest(ROOT / "selection.json")
    assert frozen["time"] <= sealed["utc"]
    assert set(sealed["scores"]) == {"test", "fresh"}
    for part, h in sealed["scores"].items():
        assert h == digest(R / (part + "_scores.npz"))
    for name, h in frozen["code"].items():
        assert digest(ROOT / name) == h
    return loadjson(ROOT / "selection.json")


def references(k, z):
    tags = {"fresh": ["Cat", "Speech"], "test": ["dog_noise"]}
    labels = {"dog": anno(k)}
    labels.update({a.lower(): anno(k, (a,)) for a in tags[k]})
    t = {}
    for name, lab in labels.items():
        seconds = np.array(
            [
                coverage(lab[Path(p).name], s / SR)[0]
                for p, s in zip(z["paths"], z["offsets"])
            ]
        )
        if name == "dog":
            t["seconds"] = seconds
            t["y"] = seconds > 0
        else:
            t[name] = seconds > 0
    assert (len(t["y"]), sum(t["y"])) == {"test": (3494, 1805), "fresh": (18724, 1851)}[
        k
    ]
    return t


def pr_diagnostic(q, y):
    _, p, r, f = curve(q, y)
    return {
        "best_min": float(np.minimum(p, r).max()),
        "best_f1": float(f.max()),
        "ap": float(p @ np.diff(np.r_[0, r])),
        "recall_at_p95": float(r[p >= 0.95].max(initial=0)),
        "precision_at_r95": float(p[r >= 0.95].max(initial=0)),
        "simultaneous_95": bool(((p >= 0.95) & (r >= 0.95)).any()),
    }


def paired(preds, group, y):
    g, ii = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(8420)
    count = len(g)
    # Resample channels or entire source videos, preserving paired outcomes.
    freqs = rng.multinomial(count, np.ones(count) / count, 3000).astype(float)
    raw = {}
    for n, p in preds.items():
        a = freqs @ np.stack(
            [
                np.bincount(ii, weights=b, minlength=count)
                for b in (p & y, p & ~y, ~p & y)
            ],
            1,
        )
        tp, fp, fn = a.T
        raw[n] = np.stack(
            [
                tp / (tp + fp).clip(1),
                tp / (tp + fn).clip(1),
                2 * tp / (2 * tp + fp + fn).clip(1),
            ],
            1,
        )

    def ci(d):
        return {
            k: np.percentile(d[:, j], [2.5, 97.5]).tolist()
            for j, k in enumerate(("precision", "recall", "f1"))
        }

    return {
        k: {"absolute": ci(d), "vs_v5": ci(d - raw["v5"]), "vs_v4": ci(d - raw["v4"])}
        for k, d in raw.items()
    }


def failures(z, t, p):
    y = t["y"]
    dur = t["seconds"]
    inside = set(z["paths"][y])
    has = np.array([a in inside for a in z["paths"]])
    bins = {
        "up_to_100ms": y & (dur <= 0.1 + 1.0e-9),
        "100_to_500ms": (dur > 0.1 + 1.0e-9) & (dur <= 0.5 + 1.0e-9),
        "over_500ms": dur > 0.5 + 1.0e-9,
        "negative_in_positive_file": ~y & has,
        "negative_in_negative_file": ~has,
    }
    for tag in ("cat", "speech", "dog_noise"):
        if tag in t:
            bins[tag + "_positive"] = t[tag] & y
            bins[tag + "_negative"] = t[tag] & ~y
    return {
        k: {
            "n": int(m.sum()),
            "detected": int((m & p).sum()),
            "errors": int((m & (p != y)).sum()),
        }
        for k, m in bins.items()
    }


def gate(z, y, b, previous):
    out = {}
    cfg = loadjson(ROOT / "reference/previous.json")
    for kind in ("raw", "mel"):
        for key in ("1000", "995", "990", "980", "950"):
            cut = cfg["gates"][kind][key]["cut"]
            keep = previous[kind] >= cut
            passed = np.isin(z["chunk"], np.unique(z["chunk"][keep]))
            out[kind + key] = {
                "skipped_windows": int((~keep).sum()),
                "positive_rejected": int((~keep & y).sum()),
                "skipped_chunks": int(
                    len(set(z["chunk"])) - len(set(z["chunk"][keep]))
                ),
                "cut": cut,
                "window_stop": report(b & keep, y, 1),
                "chunk_stop": report(b & passed, y, 1),
            }
    return out


def assess(z, t, old, cfg):
    y = t["y"]
    scores = {key: z[key] for key in (*MODES, "v4", "v5")}
    preds = {
        key: q >= cfg.get(key, {}).get("threshold", 0) for key, q in scores.items()
    }
    preds["v4fusion"] = old["v4"].astype(bool)
    assert not np.any(preds["v5"] != old["v5"].astype(bool))
    d = {
        "windows": len(y),
        "positive": int(y.sum()),
        "files": len(set(z["paths"])),
        "chunks": len(set(z["chunk"])),
        "groups": len(set(z["groups"])),
        "models": {},
        "clip": {},
    }
    for key, b in preds.items():
        q = scores.get(key, b)
        v = report(
            q, y, cfg.get(key, {}).get("threshold", 1 if key == "v4fusion" else 0)
        )
        if key in scores:
            v["ranking"] = pr_diagnostic(q, y)
        v["errors"] = failures(z, t, b)
        d["models"][key] = v
        if key in MODES:
            r, u, _ = clipview(q, y, np.zeros(len(y), bool), z["paths"])
            d["clip"][key] = report(r, u, cfg[key]["clip"]["threshold"])
    d["intervals"] = paired(preds, z["groups"], y)
    d["gates"] = gate(z, y, preds[cfg["primary"]], old)
    return d


def write_csv(k, z, t, cfg):
    with (R / (k + "_windows.csv")).open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "path",
                "channel_or_video",
                "start_s",
                "overlap_s",
                "truth",
                "v4",
                "v5",
                *MODES,
                "primary_dog",
            ]
        )
        for j, y in enumerate(t["y"]):
            w.writerow(
                [
                    z["paths"][j],
                    z["groups"][j],
                    z["offsets"][j] / SR,
                    round(t["seconds"][j], 6),
                    int(y),
                    int(z["v4"][j] >= 0),
                    int(z["v5"][j] >= 0),
                    *[round(z[v][j], 8) for v in MODES],
                    int(z[cfg["primary"]][j] >= cfg[cfg["primary"]]["threshold"]),
                ]
            )


def run(check):
    cfg = verify()
    allres = {"primary": cfg["primary"], "threshold": cfg[cfg["primary"]]["threshold"]}
    shared = loadjson(R / "known_overlap.json")["shared_video_ids"]
    for k in ("test", "fresh"):
        z = dict(np.load(R / (k + "_scores.npz")))
        old = dict(np.load(ROOT / "reference" / (k + ".npz")))
        for name in ("paths", "offsets"):
            np.testing.assert_array_equal(z[name], old[name])
        path = R / (k + "_truth.npz")
        if check:
            t = dict(np.load(path))
        else:
            t = references(k, z)
            np.savez_compressed(path, **t)
            write_csv(k, z, t, cfg)
        allres[k] = assess(z, t, old, cfg)
        if k == "fresh":
            keep = ~np.isin(z["groups"], shared[k])
            assert len(set(z["groups"][keep])) == 940
            allres["excluding_known_overlap"] = assess(
                *[{a: b[keep] for a, b in obj.items()} for obj in (z, t, old)], cfg
            )
    if check:
        assert allres == loadjson(R / "metrics.json")
        for k, h in loadjson(R / "graded.json")["hashes"].items():
            assert digest(R / k) == h
    else:
        dump(R / "metrics.json", allres)
        files = [
            "metrics.json",
            "predictions.json",
            "frozen.json",
            "test_truth.npz",
            "fresh_truth.npz",
            "test_windows.csv",
            "fresh_windows.csv",
        ]
        dump(
            R / "graded.json",
            {
                "utc": datetime.now(UTC).isoformat(),
                "hashes": {n: digest(R / n) for n in files},
            },
            exclusive=True,
        )
    for k in ("test", "fresh", "excluding_known_overlap"):
        for mode, v in allres[k]["models"].items():
            print(
                k,
                mode,
                *[
                    round(v[n], 5)
                    for n in ["precision", "recall", "f1", "accuracy", "tp", "fp", "fn"]
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
