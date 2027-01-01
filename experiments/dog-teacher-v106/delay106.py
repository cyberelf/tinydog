"""Measure a deadline change with frozen held-out alarms and no new score fitting."""

import argparse
from pathlib import Path
from collections import Counter
import json
import numpy as np
from event102 import EPS, groups, alarms, counts
from score103 import development
from rolling103 import DEV
from causal104 import TMP as TMP104, RES as RES104
from rolling103 import TMP as TMP103, RES as RES103
from rolling105 import TMP as TMP105, RES as RES105

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TIMES = (100, 200, 300, 400, 500, 600, 750, 1000, 1500, 2000, 3000)
FILES = {
    "basic103": (TMP103, RES103),
    "basic105": (TMP105, RES105),
    "first104": (TMP104, RES104),
    "voice104": (TMP104, RES104),
    "room104": (TMP104, RES104),
    "firsthome104": (TMP104, RES104),
    "mix104": (TMP104, RES104),
}


def profile(d, x, expected):
    dt = []
    m = 0
    false = Counter()
    misses = Counter()
    splits = Counter()
    total = 0
    after = 0
    for j in np.flatnonzero(d.fold >= 0):
        ix = slice(d.starts[j], d.starts[j] + d.cnt[j])
        v = d.times[ix]
        output = alarms(v, x[ix])
        a = np.array([r.sent for r in output])
        active = v[x[ix]]
        m += len(a)
        ref = groups(d.truth[j])
        total += len(ref)
        used = set()
        # A new onset ends the eligibility of the preceding onset, even when
        # evaluating a deadline longer than the gap. All outputs stay fixed.
        onset = np.array([e[0][0] for e in ref])
        for k, t in enumerate(onset):
            limit = onset[k + 1] if k + 1 < len(onset) else np.inf
            ids = np.flatnonzero((a > t + EPS) & (a < limit - EPS))
            delay = a[ids[0]] - t if len(ids) else np.inf
            dt.append(delay)
            cold = "first_half_second" if t < 0.5 - EPS else "other"
            splits[cold] += 1
            if delay <= 0.5 + EPS:
                splits[cold + "_fast"] += 1
            if delay <= 1.0 + EPS:
                used.add(int(ids[0]))
                splits[cold + "_hit"] += 1
                continue
            if delay <= 3.0 + EPS and a[ids[0]] > ref[k][-1][1] + EPS:
                after += 1
            if np.any((active > t + EPS) & (active <= t + 1.0 + EPS)):
                misses["held_by_previous_alarm"] += 1
            elif delay <= 3.0 + EPS:
                misses["first_seen_between_1s_and_3s"] += 1
            else:
                misses["not_seen_by_3s"] += 1
        for i, t in enumerate(a):
            if i in used:
                continue
            if not len(ref):
                false["no_dog_in_file"] += 1
            elif np.any((onset >= t - EPS) & (onset < t + 0.25 + EPS)):
                false["within_250ms_before"] += 1
            elif t <= onset[0] + EPS:
                false["before_first"] += 1
            else:
                false["later_or_repeated"] += 1
    curve = {}
    for limit in TIMES:
        tp = int(np.sum(np.array(dt) <= limit / 1000 + EPS))
        curve[str(limit)] = counts(tp, m, total)
    if curve["1000"] != expected["metrics"] or curve["500"]["tp"] != expected["fast"]:
        raise ValueError("agreement")
    if (
        sum(false.values()) != expected["metrics"]["fp"]
        or sum(misses.values()) != expected["metrics"]["fn"]
    ):
        raise ValueError("decomposition")
    return dict(
        curve=curve,
        false=dict(false),
        missed=dict(misses),
        starts=dict(splits),
        late_after_end=after,
    )


def run(p, keys):
    d, _, _ = development(p)
    for version in keys:
        tmp, res = FILES[version]
        expected = json.loads((res / f"{version}_{p}.json").read_text())
        results = {}
        with np.load(tmp / f"{version}_{p}.npz") as masks:
            if set(masks.files) != set(expected):
                raise ValueError("candidates")
            for k in masks:
                z = profile(d, masks[k], expected[k])
                results[k] = z
                if k in ("dog", "voice", "recent") or k.endswith(
                    ("_early_start", "average_start", "average_confirm")
                ):
                    print(
                        p,
                        version,
                        k,
                        [
                            z["curve"][str(t)]["tp"]
                            for t in [300, 500, 750, 1000, 1500, 2000, 3000]
                        ],
                        z["missed"],
                        z["false"],
                        z["late_after_end"],
                        flush=True,
                    )
        RES.mkdir(exist_ok=True)
        (RES / f"{version}_{p}.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=DEV)
    ap.add_argument("models", nargs="+", choices=FILES)
    a = ap.parse_args()
    run(a.part, a.models)
