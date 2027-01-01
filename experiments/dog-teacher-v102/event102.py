"""Alarm evaluation on audio time in seconds. No score or threshold fitting."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

GAP = 1.5
FAST = 0.5
LIMIT = 1.0
EPS = 1.0e-9


@dataclass(frozen=True)
class Alert:
    heard: float  # exclusive audio cutoff
    sent: float  # output time, including compute when measuring a physical device


def groups(intervals, gap=GAP):
    if not isfinite(gap) or gap <= 0:
        raise ValueError("gap")
    out = []
    end = -1
    for a, b in sorted(intervals):
        if not (isfinite(a) and isfinite(b) and 0 <= a < b):
            raise ValueError("interval")
        if not out or a - end >= gap - EPS:
            out.append([])
        out[-1].append((a, b))
        end = max(end, b)
    return out


def clipped(row):
    stop = row["samples"] / 16000
    result = []
    for a, b in row["reference"]:
        x = max(0, a)
        y = min(stop, b)
        if x >= y:
            raise ValueError("reference outside actual recording")
        result.append((x, y))
    return sorted(result)


def counts(tp, n, m):
    if not (0 <= tp <= min(n, m)):
        raise ValueError("paired counts")
    return dict(
        tp=tp,
        fp=n - tp,
        fn=m - tp,
        precision=tp / max(1, n),
        recall=tp / max(1, m),
        f1=2 * tp / max(1, n + m),
        passed=bool(n and m and 20 * tp >= 19 * max(n, m)),
    )


def empty():
    return dict(
        episodes=0,
        alarms=0,
        matched=0,
        fast=0,
        empty_alarms=0,
        empty_seconds=0.0,
        unmatched_in_positive=0,
        delays=[],
    )


def pairing(episodes, alarms, limit=LIMIT):
    if not 0 < limit <= GAP:
        raise ValueError("deadline")
    # Real-time scoring. With a deadline shorter than the gap, eligible windows
    # are disjoint. An alert must have consumed some post-onset samples.
    onsets = [e[0][0] for e in episodes]
    if any(b - a < GAP - EPS for a, b in zip(onsets, onsets[1:])):
        raise ValueError("overlapping deadlines")
    pairs = []
    i = 0
    last = -1
    for j, a in enumerate(alarms):
        if not (0 <= a.heard <= a.sent and last <= a.sent and isfinite(a.sent)):
            raise ValueError("timestamps")
        last = a.sent
        while i < len(onsets) and a.sent > onsets[i] + limit + EPS:
            i += 1
        if i < len(onsets) and a.heard > onsets[i] + EPS:
            pairs.append((i, j, a.sent - onsets[i]))
            i += 1
    return pairs


def count_file(ref, duration, alarms):
    if not (0 < duration and all(a.heard <= duration + EPS for a in alarms)):
        raise ValueError("audio horizon")
    episodes = groups(ref)
    hit = pairing(episodes, alarms)
    dt = [v for _, _, v in hit]
    return dict(
        episodes=len(episodes),
        alarms=len(alarms),
        matched=len(hit),
        fast=sum(1 for t in dt if t <= FAST + EPS),
        empty_alarms=0 if episodes else len(alarms),
        empty_seconds=0.0 if episodes else duration,
        unmatched_in_positive=len(alarms) - len(hit) if episodes else 0,
        delays=dt,
    )


def summarize(rows):
    d = empty()
    for r in rows:
        for k in d:
            d[k] += r[k]
    delays = d.pop("delays")
    if (
        d["matched"] != len(delays)
        or d["alarms"] != len(delays) + d["empty_alarms"] + d["unmatched_in_positive"]
    ):
        raise ValueError("accounting")
    m = counts(d["matched"], d["alarms"], d["episodes"])
    return dict(
        **d,
        metrics=m,
        within_500ms=d["fast"] / max(1, d["episodes"]),
        median_matched_ms=1000 * median(delays) if delays else None,
        empty_alerts_per_hour=3600 * d["empty_alarms"] / d["empty_seconds"]
        if d["empty_seconds"]
        else None,
        goals=bool(m["passed"] and 10 * d["fast"] >= 9 * d["episodes"]),
    )


def alarms(times, active, gap=GAP, compute=0.0):
    # Every hit keeps the notification active. A fixed cooldown from the first
    # alarm would retrigger during a prolonged, continuously detected bark.
    if not (isfinite(gap) and gap > 0 and isfinite(compute) and compute >= 0):
        raise ValueError("timing")
    out = []
    last = None
    previous = -1
    for t, ok in zip(times, active, strict=True):
        if not (previous < t and isfinite(t) and t > 0):
            raise ValueError("steps")
        if ok:
            if last is None or previous - last >= gap - EPS:
                out.append(Alert(float(t), float(t + compute)))
            last = t
        previous = t
    return out
