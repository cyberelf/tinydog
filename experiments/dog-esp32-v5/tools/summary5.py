"""Build a short audit table from integer counts, keeping dev and replay separate."""

import csv
import io
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("tp", "fp", "fn", "tn")
PAIRS = {
    "accuracy": "ESP1-accuracy",
    "compact": "ESP2-compact",
    "tiny": "ESP4-joint",
    "home": "ESP2-home",
    "voice": "ESP2-voice",
}


PROFILES = ("accuracy", "compact", "tiny", "voice", "home")
SOURCES = {
    "trunk": "control equal domain edge adaptive more room near long dry inside inside2 innermix innerdry near2 near3 nearmix shorter bark bark2 barkmix barkwide",
    "layer11": "control equal near domain edge adaptive more",
    "v2-compact": "equal domain adaptive more edge near room dry short shortmix mini tiny",
    "v2-accuracy": "control equal domain edge adaptive near more",
    "v2-home": "inside inside2 innermix innerdry",
    "v4-joint": "base small smallmix short shortmix mini tiny",
}


def choices(runs):
    out = {}
    for key in PROFILES:
        budget = {"compact": 303032, "tiny": 57728}.get(key, 1357200)
        task = key if key in ("voice", "home") else "joint"
        names = [
            k
            for k, r in runs.items()
            if r["task"] == task and r["model_bytes"] <= budget
        ]
        out[key] = max(
            names, key=lambda k: (runs[k]["screen"]["mean_ba"], -runs[k]["model_bytes"])
        )
    return out


def stats(row):
    tp, fp, fn, tn = (int(row[k]) for k in FIELDS)
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    return {
        "ba": 50 * (tpr + tnr),
        "recall": 100 * tpr,
        "specificity": 100 * tnr,
        "precision": 100 * tp / (tp + fp) if tp + fp else None,
        "fpr": 100 * fp / (tn + fp),
    }


def baseline():
    with (ROOT.parents[1] / "docs/balanced-accuracy.csv").open() as f:
        return {
            (r["model"], r["split"]): r
            for r in csv.DictReader(f)
            if r["rule"] == "dev_ba"
        }


def summarize(directory):
    ref = baseline()

    def read(key):
        return json.loads((directory / f"{key}.json").read_bytes())

    report, dev, lock = map(read, ("report", "development", "frozen"))
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(
        [
            "profile",
            "model_bytes",
            "split",
            "threshold",
            *FIELDS,
            "ba_pct",
            "recall_pct",
            "specificity_pct",
            "precision_pct",
            "fpr_pct",
            "reference",
            "reference_ba_pct",
            "delta_ba_pp",
        ]
    )
    for key, base in PAIRS.items():
        rec = lock["models"][key]
        size = dev["runs"][rec["name"]]["model_bytes"]
        values = {}
        for part in ("valid", "cal", "test", "fresh", "anonymous72"):
            if part not in report[key]:
                continue
            r = report[key][part]["common"]["windows"]
            v = stats(r)
            old = stats(ref[base, part])["ba"]
            values[part] = [v["ba"], old]
            w.writerow(
                [
                    key,
                    size,
                    part,
                    rec["common"],
                    *(r[k] for k in FIELDS),
                    *(f"{x:.6f}" if x is not None else "" for x in v.values()),
                    base,
                    f"{old:.6f}",
                    f"{v['ba'] - old:.6f}",
                ]
            )
        if "test" in values and "fresh" in values:
            ba, old = [
                mean(x) for x in zip(values["test"], values["fresh"], strict=True)
            ]
            w.writerow(
                [
                    key,
                    size,
                    "mean_test_fresh",
                    rec["common"],
                    *([""] * 4),
                    f"{ba:.6f}",
                    *([""] * 4),
                    base,
                    f"{old:.6f}",
                    f"{ba - old:.6f}",
                ]
            )
    return s.getvalue()


if __name__ == "__main__":
    import sys

    sys.stdout.write(summarize(ROOT / "results"))
