"""Select thresholds on source-separated development clips. No evaluation paths accepted."""

import json
import sys
from collections import defaultdict

import numpy as np
from decode_events import from_frames, tracks
from event_metrics import match, summary
from frames import CACHE, ROOT, SR
from targets import wins


def try_config(
    qs, active, events, truth, lengths, n_events, n_true, cut, drop, gap, minimum
):
    tp = detected = found = hit3 = hit5 = 0
    for j in active:
        n = lengths[j]
        intervals = from_frames(qs[j], cut - drop, minimum, gap, 0, n / SR, cut)
        if not intervals:
            continue
        found += len(intervals)
        if events[j]:
            hit3 += match(events[j], intervals, 0.30)
            hit5 += match(events[j], intervals, 0.50)
        z = wins(intervals, n)
        tp += np.count_nonzero(truth[j] & z)
        detected += np.count_nonzero(z)
    w = summary([tp, detected, n_true])
    e3 = summary([hit3, found, n_events])
    e5 = summary([hit5, found, n_events])
    b = 0.6 * min(w["precision"], w["recall"]) + 0.4 * w["f1"]
    return dict(
        windows=w,
        events30=e3,
        events50=e5,
        objectives=dict(
            joint=0.55 * b + 0.25 * e3["f1"] + 0.2 * e5["f1"],
            alert=b,
            event=0.45 * e3["f1"] + 0.55 * e5["f1"],
            sensitive=0.60 * w["f1"] + 0.40 * w["recall"],
        ),
    )


def tune(part):
    if part not in ("cal", "valid"):
        raise ValueError("development only")
    base = CACHE / part
    data = tracks(part)
    manifest = json.loads((base / "manifest.json").read_text())["files"]
    assert [k for k, n, s in data] == [x[0] for x in manifest]
    ref = json.loads((base / "targets.json").read_text())
    lengths = [n for k, n, s in data]
    truth = [wins(e, n) for e, n in zip(ref, lengths, strict=True)]
    n_true = int(sum(y.sum() for y in truth))
    n_events = sum(map(len, ref))
    candidates = defaultdict(list)
    for kind, alpha in [
        ("acoustic", 1),
        ("frame", 0),
        ("complete", 0.25),
        ("complete", 0.5),
        ("complete", 0.75),
        ("whole_only", 1.0),
    ]:
        qs = [
            s[:, 2] if kind == "acoustic" else (1 - alpha) * s[:, 0] + alpha * s[:, 1]
            for k, n, s in data
        ]
        maxima = np.array([v.max() for v in qs])
        for drop in (0.0, 1.5, 3.0):
            for gap in (1, 3, 6):
                for minimum in (2, 4):
                    series = []
                    for cut in np.arange(-1.5, 4.51, 0.25):
                        z = try_config(
                            qs,
                            np.flatnonzero(maxima >= cut),
                            ref,
                            truth,
                            lengths,
                            n_events,
                            n_true,
                            cut,
                            drop,
                            gap,
                            minimum,
                        )
                        z["cfg"] = dict(
                            kind=kind,
                            alpha=alpha,
                            cut=float(cut),
                            drop=drop,
                            gap=gap,
                            minframes=minimum,
                            pad=0,
                        )
                        series.append(z)
                    for i, z in enumerate(series[1:-1], 1):
                        z["smoothed"] = {
                            k: float(
                                np.mean(
                                    [u["objectives"][k] for u in series[i - 1 : i + 2]]
                                )
                            )
                            for k in z["objectives"]
                        }
                        candidates[kind].append(z)
        print(part, kind, alpha, len(candidates[kind]), flush=True)
    best = {}
    for k, entries in candidates.items():
        choices = (
            ["joint", "alert", "event", "sensitive"] if k == "complete" else ["joint"]
        )
        for name in choices:
            v = max(entries, key=lambda x: x["smoothed"][name])
            best[name if k == "complete" else k] = v
    for k, b in best.items():
        print(
            k,
            b["cfg"],
            [round(b["windows"][j], 4) for j in ("precision", "recall", "f1")],
            round(b["events30"]["f1"], 4),
            round(b["events50"]["f1"], 4),
        )
    dst = ROOT / "results" / ("choice_" + part + ".json")
    dst.write_text(
        json.dumps(
            dict(
                part=part,
                n_true=n_true,
                n_events=n_events,
                ranking="three-threshold mean",
                models=best,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    tune(sys.argv[1])
