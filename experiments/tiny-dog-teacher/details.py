"""Tabulate the pre-registered outputs. Do not use these labels in model selection."""

import csv
import json

import numpy as np
from report import ROOT, R, scores


def writecsv(name, rows):
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    specs = json.loads((ROOT / "lock.json").read_text())
    with (R / "windows.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["split"] == "-1"]
    x = dict(np.load(R / "windows_test.npz"))
    base = np.load(R / "previous.npz")
    labels = x["y"].astype(bool)
    output = [
        dict(
            path=r["path"],
            channel=r["group"],
            start_seconds=int(r["offset"]) / 16000,
            dog=int(y),
            tag=r["tag"],
            active_10ms_bins=int(d),
            esp32=int(b >= base["threshold"]),
        )
        for r, y, d, b in zip(data, labels, x["duration"], base["score"], strict=True)
    ]
    for kind in ["single", "context"]:
        s = scores(x, specs[kind]["weights"])
        for r, q in zip(output, s, strict=True):
            r[kind + "_logit"] = float(q)
            r[kind + "_balance"] = int(q >= specs[kind]["threshold"])
            r[kind + "_recall90"] = int(q >= specs[kind]["recall_cut"])
    writecsv("test_windows.csv", output)
    channels = []
    for g in sorted({r["channel"] for r in output}):
        rows = [r for r in output if r["channel"] == g]
        y = np.array([r["dog"] for r in rows], bool)
        stats = dict(
            channel=g,
            files=len({r["path"] for r in rows}),
            windows=len(y),
            positive=int(y.sum()),
            negative=int((~y).sum()),
        )
        for k in ["esp32", "single_balance", "context_balance", "context_recall90"]:
            pred = np.array([r[k] for r in rows], bool)
            stats[k + "_fp"] = int((pred & ~y).sum())
            stats[k + "_fn"] = int((~pred & y).sum())
        channels.append(stats)
    writecsv("channels.csv", sorted(channels, key=lambda v: -v["context_recall90_fp"]))


if __name__ == "__main__":
    main()
