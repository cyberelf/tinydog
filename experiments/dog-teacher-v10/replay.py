"""Verify saved per-recording counts and source hashes using only Python's standard library."""

import csv
import json
from collections import Counter, defaultdict

from freeze import ROOT, sha


def scores(h, d, t):
    if not 0 <= h <= min(d, t):
        raise ValueError((h, d, t))
    p = h / max(1, d)
    r = h / max(1, t)
    return dict(
        tp=h,
        fp=d - h,
        fn=t - h,
        precision=p,
        recall=r,
        f1=2 * h / max(1, d + t),
        both95=min(p, r) >= 0.95,
    )


def summarize(rows):
    z = Counter()
    for r in rows:
        z.update(r)
    return dict(
        windows=scores(z["tp"], z["found"], z["positive"]),
        events30=scores(z["match30"], z["events"], z["references"]),
        events50=scores(z["match50"], z["events"], z["references"]),
        files=len(rows),
        positive_files=z["positive_file"],
        files_with_positive_hit=z["hit_file"],
        files_missed=z["positive_file"] - z["hit_file"],
        negative_files_with_alert=z["negative_with_alert"],
        alerts_in_negative_files=z["negative_alerts"],
        n_windows=z["n_windows"],
        fragmented_refs=z["fragmented_refs"],
        joined_predictions=z["joined_predictions"],
    )


def read(part):
    data = defaultdict(list)
    with (ROOT / "results" / f"{part}.csv").open() as f:
        for r in csv.DictReader(f):
            name = r.pop("model")
            a = {k: int(v) for k, v in r.items()}
            if not (
                0
                <= a["tp"]
                <= min(a["found"], a["positive"])
                <= max(a["found"], a["positive"])
                <= a["n_windows"]
                and 0
                <= a["match50"]
                <= a["match30"]
                <= min(a["events"], a["references"])
                and a["events50"] == a["events"]
                and a["references50"] == a["references"]
                and a["recording"] == len(data[name])
                and a["hit_file"] == int(a["tp"] > 0)
                and a["positive_file"] == int(a["positive"] > 0)
            ):
                raise ValueError((part, name, a))
            data[name].append(a)
    return data


def check():
    result = ROOT / "results"
    frozen = json.loads((ROOT / "frozen.json").read_text())
    for k, d in frozen["files"].items():
        if sha(ROOT / k) != d:
            raise ValueError(k)
    if (ROOT / "models").exists() and any((ROOT / "models").glob("*.safetensors")):
        for k, d in frozen["heads"].items():
            if sha(ROOT / k) != d:
                raise ValueError(k)
    expected = json.loads((result / "metrics.json").read_text())
    for part in ("fresh", "no_known_overlap", "test"):
        records = read("test" if part == "test" else "fresh")
        total = {
            k: summarize(
                [r for r in data if part != "no_known_overlap" or not r["excluded"]]
            )
            for k, data in records.items()
        }
        if total != expected[part]:
            raise ValueError(part)
        key = total[frozen["primary"]]
        print(
            part,
            key["files"],
            "files",
            key["n_windows"],
            "windows |",
            *[
                f"{metric} F1 {key[metric]['f1']:.2%}"
                for metric in ("windows", "events30", "events50")
            ],
        )
    print("V10 code lock, recordings, thresholds and scores OK")


if __name__ == "__main__":
    check()
