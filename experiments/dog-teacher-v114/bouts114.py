"""Offline, one-to-one bout coverage. Bidirectional inference cannot measure latency."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from event102 import EPS, GAP, groups
from pool71 import labels

from compare114 import read_part
from measures114 import CUTS, report
from score114 import join, load_raw

STAGES = ("overlap", "gate", "raw", "isolated")
FIELDS = {
    "valid": (("barkopedia_dev", "broad"),),
    "event": (("field_all", "poly"),),
    "background": (("field_all", "poly"),),
    "play": (
        ("play_broad", "broad"),
        ("play_without_pant", "vocal"),
        ("play_bark", "Bark/yelp"),
    ),
}


def active_intervals(c, cut):
    edges = np.flatnonzero(np.diff(np.r_[False, c.score >= cut, False]))
    return [
        (int(a) / 25, min(int(b) / 25, c.samples / 16000))
        for a, b in edges.reshape(-1, 2)
    ]


def paired(reference, predictions):
    """Pair bouts only on actual overlapping activity, including partial tail bins."""
    ref, pred = groups(reference), groups(predictions)
    # Nonoverlapping groups cannot have crossing matches. Take the first
    # feasible pair without allowing one sustained detection to count twice.
    j = hits = 0
    for event in ref:
        end = max(b for _, b in event)
        for k in range(j, len(pred)):
            if pred[k][0][0] >= end:
                break
            if any(min(b, d) > max(a, c) + EPS for a, b in event for c, d in pred[k]):
                j = k + 1
                hits += 1
                break
    return hits, len(pred) - hits, len(ref) - hits, 0 if ref else len(pred)


def cat_overlap(paired_clips):
    """Post-hoc check on unlabelled-as-dog tracks. Temporal overlap, not cause."""
    p, _ = labels()
    totals = {
        "cat_files": 0,
        "cat_files_hit": 0,
        "overlapping": 0,
        "on_cat_files": 0,
        "total": 0,
    }
    for c, predictions in paired_clips:
        ref = [(a, b) for tag, a, b in p[c.group] if tag == "Cat fight and moans"]
        alarms = groups(predictions)
        totals["total"] += len(alarms)
        if ref:
            totals["cat_files"] += 1
            totals["cat_files_hit"] += int(bool(alarms))
            totals["on_cat_files"] += len(alarms)
            totals["overlapping"] += sum(
                any(min(b, d) > max(a, t) + EPS for a, b in ref for t, d in alarm)
                for alarm in alarms
            )
    return totals


def run():
    removed = json.loads(Path("screen114.json").read_text())["removed"]
    main = json.loads(Path("out114/report.json").read_text())
    result = {"gap": GAP, "methods": {}, "background_cat": {}}
    # The last grouped count is an FP subset. A bout has no TN count.
    tables = {
        m: defaultdict(lambda: defaultdict(lambda: np.zeros(4, "int64")))
        for m in (*CUTS, *STAGES)
    }
    for p, targets in FIELDS.items():
        skip = removed.get(p, [])
        loaded = load_raw(p)
        if loaded[1]["prediction"] != main["corpora"][p]["prediction"]:
            raise ValueError("different score cache")
        clips = join(p, loaded[0], skip)
        for name, by_metric in tables.items():
            if name in CUTS:
                paired_clips = [(c, active_intervals(c, CUTS[name])) for c in clips]
            else:
                paired_clips, digest = read_part(p, skip, name, loaded)
                source = json.loads(Path(f"out114/{name}.json").read_text())
                if source["predictions"][p] != digest:
                    raise ValueError("different stage cache")
            if p == "background":
                result["background_cat"][name] = cat_overlap(paired_clips)
            for key, field in targets:
                for c, spans in paired_clips:
                    by_metric[key][c.group] += paired(c.events[field], spans)
    clean = {}
    for name, by_metric in tables.items():
        clean[name], metrics = {}, {}
        for key, by_group in by_metric.items():
            a = np.stack(list(by_group.values()))
            clean[name][key] = a.tolist()
            r = report(a, last="empty_fp")
            if key == "field_all":
                r["empty_per_hour"] = round(
                    r["empty_fp"] / main["background"]["hours"], 4
                )
            metrics[key] = r
            print(
                name,
                key,
                r["tp"],
                r["fp"],
                r["fn"],
                r["precision"],
                r["recall"],
                r.get("empty_per_hour", ""),
            )
        result["methods"][name] = metrics
    Path("out114/bouts.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    Path("out114/bout_groups.json").write_text(
        json.dumps(clean, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    run()
