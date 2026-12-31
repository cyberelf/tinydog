"""Tune complete-proposal confirmation on development recordings only."""

import itertools
import json
import sys

import numpy as np
import torch
from confirm import score_clip, strength
from decode_events import models
from event_metrics import match, summary
from events import clips
from frames import CACHE, ROOT
from targets import wins


def calibrate(part):
    if part not in ["cal", "valid"]:
        raise ValueError("development only")
    nets = models("room" if part == "cal" else "strong")
    cfgs = [
        dict(edge=e, gap=g, minframes=m, valley=v)
        for e, g, m, v in itertools.product(
            (-1.25, -0.25, 0.75, 1.75, 2.75), (0, 1, 3), (2, 4), (0.0, 1.5, 3.0)
        )
    ]
    cuts = np.arange(-2.0, 5.01, 0.25)
    mixes = [0.6, 1.0]
    scores = np.zeros((len(cfgs), len(mixes), len(cuts), 5), "int64")
    labels = json.loads((CACHE / part / "targets.json").read_text())
    positive = 0
    n_events = sum(map(len, labels))
    for c, ref in zip(clips(part), labels, strict=True):
        truth = wins(ref, c.samples)
        positive += int(truth.sum())
        cache = {}
        for k, scored in enumerate(score_clip(c, nets, cfgs)):
            if not scored:
                continue
            for i, mix in enumerate(mixes):
                end = np.searchsorted(
                    cuts, [strength(s, f, mix) for iv, s, f in scored], side="right"
                )
                start = 0
                for stop in sorted(set(end)):
                    if stop <= start:
                        continue
                    pred = tuple(
                        x[0] for x, j in zip(scored, end, strict=True) if j >= stop
                    )
                    if pred not in cache:
                        z = wins(pred, c.samples)
                        cache[pred] = [
                            int((truth & z).sum()),
                            int(z.sum()),
                            match(ref, pred, 0.3),
                            match(ref, pred, 0.5),
                            len(pred),
                        ]
                    scores[k, i, start:stop] += cache[pred]
                    start = stop
    choices = []
    for k, cfg in enumerate(cfgs):
        for j, mix in enumerate(mixes):
            series = []
            for cut, (tp, det, h3, h5, count) in zip(cuts, scores[k, j], strict=True):
                w = summary([tp, det, positive])
                e = summary([h3, count, n_events])
                f = summary([h5, count, n_events])
                b = 0.6 * min(w["precision"], w["recall"]) + 0.4 * w["f1"]
                series.append(
                    dict(
                        cfg={**cfg, "mix": mix, "cut": float(cut)},
                        windows=w,
                        events30=e,
                        events50=f,
                        objectives=dict(
                            confirmed=0.55 * b + 0.25 * e["f1"] + 0.2 * f["f1"],
                            localize=0.45 * e["f1"] + 0.55 * f["f1"],
                            balanced=b,
                        ),
                    )
                )
            for idx, r in enumerate(series[1:-1], 1):
                r["smoothed"] = {
                    k: float(
                        np.mean([s["objectives"][k] for s in series[idx - 1 : idx + 2]])
                    )
                    for k in r["objectives"]
                }
                choices.append(r)
    best = {}
    for k in ("confirmed", "localize", "balanced", "valley"):
        pool = (
            [c for c in choices if c["cfg"]["valley"] > 0] if k == "valley" else choices
        )
        target = "confirmed" if k == "valley" else k
        r = best[k] = max(pool, key=lambda s: s["smoothed"][target])
        print(
            part,
            k,
            r["cfg"],
            [round(r["windows"][x], 4) for x in ["precision", "recall", "f1"]],
            round(r["events30"]["f1"], 4),
            round(r["events50"]["f1"], 4),
        )
    dest = ROOT / "results" / f"confirm_{part}.json"
    dest.write_text(
        json.dumps(
            dict(part=part, n_true=positive, n_events=n_events, models=best), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    calibrate(sys.argv[1])
