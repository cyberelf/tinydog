"""Offline comparison of rolling decisions and streaming confirmations on frozen ESP32 V5 scores."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
E = P / "experiments"
BASE = E / "dog-esp32-v5/results"
ARCHIVE = P.parent
sys.path[:0] = [str(P / "tools"), str(E / "dog-teacher-v102")]
import score_ba as ba  # noqa: E402
import event102 as ev  # noqa: E402

LOCK = ba.read(BASE / "frozen.json")["models"]
REPORT = ba.read(BASE / "report.json")
DEV = ("cal", "valid")
TEST = ("fresh", "anonymous72", "test")
LENGTHS = (5, 9)  # Predictions 0.5 s apart from 1 s clips: 3 s and 5 s audio.
EPS = 1e-9


@dataclass
class Audio:
    part: str
    y: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    groups: np.ndarray
    sec: np.ndarray
    ref: list

    def history(self, v, n, fill):
        # Left pad each recording separately. Never carry context between files.
        idx = np.arange(len(v))[:, None] - np.arange(n - 1, -1, -1)
        left = np.repeat(self.starts, self.ends - self.starts)
        return np.where(idx >= left[:, None], v[idx.clip(min=0)], fill)

    def complete(self, n):
        return (
            np.arange(len(self.y))
            >= np.repeat(self.starts, self.ends - self.starts) + n - 1
        )


@lru_cache(None)
def clips(p):
    """Reproduce V5 split boundaries without loading PCM or model weights."""
    if p in ("test", "fresh"):
        rows = ba.read(ARCHIVE / f"dog-teacher-v10/local/{p}.json")
        with (E / f"dog-teacher-v12/results/{p}.csv").open() as fp:
            source = [
                int(x["source"]) for x in csv.DictReader(fp) if int(x["frame"]) == 0
            ]
    else:
        cache = Path(os.environ["C"])
        meta = ba.read(cache / p / "manifest.json")["files"]
        if p == "anonymous72":
            tags = ba.read(E / "dog-teacher-v72/results/anonymous72.json")
            intervals = ba.read(cache.parent / "local72/events.json")
            labels = [r["group"] for r in tags]
            skip = {i for i, r in enumerate(tags) if not r["keep"]}
        else:
            tags = ba.read(cache / p / "supervision.json")
            intervals = [r["broad"] for r in tags]
            skip = set(
                ba.read(E / "dog-teacher-v14/results/clean14.json")["exclude"][p]
            )
            labels = [r["source"] for r in tags]
            if p == "cal":
                for (a, i), (b, j) in ba.read(
                    E / "dog-teacher-v14/results/fold_groups14.json"
                )["pairs"]:
                    if a == b == p:
                        labels[j] = labels[i]
        rows = [
            dict(samples=m[1], reference=v)
            for i, (m, v) in enumerate(zip(meta, intervals, strict=True))
            if i not in skip
        ]
        source = [x for i, x in enumerate(labels) if i not in skip]
    ref = [ev.clipped(row) for row in rows]
    lens = np.asarray([row["samples"] for row in rows])
    ends = np.cumsum(np.maximum(lens // 8000 - 1, 1))
    starts = np.r_[0, ends[:-1]]
    groups = np.unique(source, return_inverse=True)[1].reshape(-1)
    y = ba.truth(p)
    assert len(ends) == len(source) and len(y) == ends[-1]
    gold = [
        any(t < b and t + 1 > a for a, b in spans)
        for lo, hi, spans in zip(starts, ends, ref, strict=True)
        for t in np.arange(hi - lo) * 0.5
    ]
    assert np.array_equal(y, gold)
    return Audio(p, y, starts, ends, groups, lens / 16000, ref)


@lru_cache(None)
def inputs(key, part, n):
    assert part in REPORT[key]
    d = clips(part)
    cfg = LOCK[key]
    z, y = ba.scores(ARCHIVE, BASE, cfg["name"], part)
    assert ba.count(z, y, cfg["common"]) == {
        k: REPORT[key][part]["common"]["windows"][k] for k in ba.COUNTS
    }
    assert int(d.groups.max()) + 1 == REPORT[key][part]["groups"]
    h = d.history(z, n, -np.inf)
    truth = d.history(y, n, False).any(axis=1)
    return d, h, truth, d.complete(n)


def regions(group):
    # Split only across genuinely disjoint annotated intervals.
    merged = []
    for a, b in group:
        if merged and a <= merged[-1][1] + EPS:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


@lru_cache(None)
def episodes(part):
    d = clips(part)
    groups = []
    for lo, hi, ref in zip(d.starts, d.ends, d.ref, strict=True):
        t = np.arange(hi - lo) / 2
        row = []
        for ep in ev.groups(ref):
            spans = regions(ep)
            idx = lo + np.flatnonzero(
                np.logical_or.reduce([(t < b) & (t + 1 > a) for a, b in spans])
            )
            row.append((spans, idx))
        groups.append(row)
    return groups


def cap(d, current, counted, base):
    # Upper bound on the single-hit cut. Preserve at least 95% of the
    # baseline's covered bouts per development stratum when using 3 votes.
    examples = [[], []]
    for row in episodes(d.part):
        for spans, ix in row:
            if len(ix) and current[ix].max() >= base:
                value = np.inf if counted[ix].any() else current[ix].max()
                examples[int(len(spans) > 1)].append(value)
    return min([float(sorted(a)[len(a) // 20]) for a in examples if a] + [np.inf])


def tune(key, n):
    """Optimize 1 - FPR + TPR with equal development split weights."""
    low = LOCK[key]["common"]
    pairs = []
    bound = np.inf
    for p in DEV:
        if p not in REPORT[key]:
            continue
        d, h, y, m = inputs(key, p, n)
        votes = (h >= low).sum(axis=1)
        bound = min(bound, cap(d, h[:, -1], (h[:, -1] >= low) & (votes >= 3), low))
        pairs.append((h[m].max(axis=1), votes[m] >= 3, y[m]))
    levels = np.unique(np.concatenate([z[z >= low] for z, _, _ in pairs]))
    cuts = np.r_[np.float32(low), levels, np.nextafter(levels[-1], np.float32(np.inf))]
    cuts = np.unique(cuts)

    def best(use_votes, maximum):
        value = np.zeros(len(cuts))
        for peak, three, y in pairs:
            fixed = three if use_votes else np.zeros_like(y)
            for mask, sign in [(~y, 1), (y, -1)]:
                value += (
                    sign
                    * np.searchsorted(np.sort(peak[mask & ~fixed]), cuts)
                    / mask.sum()
                )
        value[cuts > maximum] = -np.inf
        # Prefer the highest cut among ties.
        return float(cuts[np.flatnonzero(value == value.max())[-1]])

    return {
        "base": low,
        "peak": best(False, np.inf),
        "hybrid": best(True, np.inf),
        "preserve": best(True, bound),
    }


def policy_names(n):
    return (
        ["any", "two", "spaced", "three"]
        + (["five"] if n == 9 else [])
        + ["peak", "hybrid", "preserve"]
    )


def apply(h, levels, policy):
    """First bit asks if the past period contains dog. Second needs a new hit."""
    a = h >= levels["base"]
    votes = a.sum(axis=1)
    if policy == "spaced":
        # First and last above-threshold outputs at least 1 second apart.
        active = (votes >= 2) & (
            (a.shape[1] - 1 - np.argmax(a[:, ::-1], axis=1) - np.argmax(a, axis=1)) >= 2
        )
    elif policy == "peak":
        active = (h >= levels["peak"]).any(axis=1)
        return active, h[:, -1] >= levels["peak"]
    else:
        active = votes >= {"any": 1, "two": 2, "three": 3, "five": 5}.get(policy, 3)
    confirmed = active & a[:, -1]
    if policy in ("hybrid", "preserve"):
        active |= (h >= levels[policy]).any(axis=1)
        confirmed |= h[:, -1] >= levels[policy]
    return active, confirmed


def freeze(dest):
    selected = {key: {str(n): tune(key, n) for n in LENGTHS} for key in LOCK}
    with dest.open("x") as f:
        f.write(json.dumps(selected, indent=2) + "\n")
    print("Calibrated on eligible development splits only.", dest)


def grouped(d, y, z, valid):
    """Counts remain grouped by original source, including overlapping windows."""
    g = np.repeat(d.groups, d.ends - d.starts)

    def hist(mask):
        return np.bincount(g[mask & valid], minlength=int(d.groups.max()) + 1)

    return np.stack([hist(m) for m in (y & z, ~y & z, y & ~z, ~y & ~z)], axis=-1)


def captured(times, base, confirmed, duration):
    """Simulate committing a 3 s pre-roll, with ordinary hits extending it."""
    clips = []
    stop = -1
    for t, hit, ok in zip(times, base, confirmed, strict=True):
        if ok and t > stop + EPS:
            start = max(0.0, t - 3)
            if clips and clips[-1][1] >= start:
                start = clips.pop()[0]
            clips.append([start, t])
        if hit and (ok or t <= stop + EPS):
            stop = min(duration, t + 1.5)
            clips[-1][1] = stop
    return clips


def report_stream(d, z, base):
    # Causal independent clock. A saved, overlapping detection and a new
    # user notification are different when the previous alert is still open.
    types = ["single", "multi"]
    r = dict(
        episodes=0,
        covered=0,
        single=0,
        multi=0,
        single_hit=0,
        multi_hit=0,
        short_single=0,
        short_single_hit=0,
        in_1s=0,
        alarms=0,
        paired_1s=0,
        paired_3s=0,
        empty_seconds=0,
        empty_alarms=0,
        empty_files=0,
        flagged_empty=0,
        late_rel_base=0,
    )
    delays = []
    added = []
    r.update(whole=0, whole_single=0, whole_multi=0, neg_saved_seconds=0.0)
    for lo, hi, sec, ref, groups in zip(
        d.starts, d.ends, d.sec, d.ref, episodes(d.part), strict=True
    ):
        times = [min(sec, 1 + i / 2) for i in range(hi - lo)]
        alarms = ev.alarms(times, z[lo:hi])
        v = ev.count_file(ref, sec, alarms)
        clips = captured(times, base[lo:hi], z[lo:hi], sec)
        r["alarms"] += len(alarms)
        r["paired_1s"] += v["matched"]
        if not groups:
            r["neg_saved_seconds"] += sum(b - a for a, b in clips)
            r["empty_files"] += 1
            r["flagged_empty"] += int(bool(alarms))
            r["empty_alarms"] += len(alarms)
            r["empty_seconds"] += sec
        for j, (spans, ix) in enumerate(groups):
            start = spans[0][0]
            kind = types[int(len(spans) > 1)]
            short = len(spans) == 1 and spans[0][1] - start <= 0.35 + EPS
            r[kind] += 1
            r["short_single"] += int(short)
            r["episodes"] += 1
            before = groups[j + 1][0][0][0] if j + 1 < len(groups) else np.inf
            r["paired_3s"] += int(
                any(
                    a.heard > start + EPS
                    and a.sent <= start + 3 + EPS
                    and a.sent < before - EPS
                    for a in alarms
                )
            )
            hits = ix[z[ix]]
            if len(hits):
                first = hits[0]
                latency = float(times[first - lo] - start)
                delta = (first - ix[base[ix]][0]) / 2
                r["covered"] += 1
                if any(a <= start + EPS and b + EPS >= spans[-1][1] for a, b in clips):
                    r["whole"] += 1
                    r["whole_" + kind] += 1
                r[kind + "_hit"] += 1
                r["short_single_hit"] += int(short)
                r["in_1s"] += int(latency <= 1 + EPS)
                r["late_rel_base"] += int(delta > 0)
                delays.append(latency)
                added.append(delta)
    r["neg_saved_seconds"] = round(r["neg_saved_seconds"], 4)
    r["empty_seconds"] = round(r["empty_seconds"], 6)
    r["median_delay_ms"] = round(float(np.median(delays)) * 1000, 2) if delays else ""
    r["mean_extra_ms"] = round(float(np.mean(added)) * 1000, 2) if added else ""
    return r


def evaluate(key, part, n, pol, levels):
    d, h, y, m = inputs(key, part, n)
    active, confirmed = apply(h, levels, pol)
    base = h[:, -1] >= levels["base"]
    assert not np.any(confirmed & ~base) and not np.any(confirmed & ~active)
    matrix = grouped(d, y, active, m)
    tp, fp, fn, tn = map(int, matrix.sum(axis=0))
    row = dict(
        profile=key,
        split=part,
        seconds=(n + 1) // 2,
        rule=pol,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        ba=round(50 * (tp / (tp + fn) + tn / (tn + fp)), 5),
        recall=round(100 * tp / (tp + fn), 5),
        fpr=round(100 * fp / (fp + tn), 5),
        precision=round(100 * tp / (tp + fp), 5),
    )
    row.update(report_stream(d, confirmed, base))
    if pol == "any":
        check = REPORT[key][part]["common"]["alarm"]
        for name, k in [
            ("paired_1s", "matched"),
            ("alarms", "alarms"),
            ("empty_alarms", "empty_alarms"),
            ("episodes", "episodes"),
            ("empty_seconds", "empty_seconds"),
        ]:
            assert abs(row[name] - check[k]) < 1e-5
    return row, matrix


def run(levels):
    for part in DEV + TEST:
        for key in LOCK:
            if part not in REPORT[key]:
                continue
            for n in LENGTHS:
                for pol in policy_names(n):
                    yield evaluate(key, part, n, pol, levels[key][str(n)])


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def estimates(m):
    tp, fp, fn, tn = m.T
    return 50 * (tp / (tp + fn) + tn / (tn + fp))


def paired(parts):
    """Resample whole sources, keeping the same source draws across each rule."""
    results = []
    for (key, p, n), rows in parts.items():
        rng = np.random.default_rng(11705)
        g = len(rows["any"])
        draws = [np.ones((1, g), dtype=float)]
        for _ in range(20):
            ids = rng.integers(0, g, size=(500, g))
            draws.append(
                np.bincount(
                    (ids + np.arange(500)[:, None] * g).ravel(), minlength=500 * g
                ).reshape(500, g)
            )
        draws = np.concatenate(draws)
        scores = {name: estimates(draws @ matrix) for name, matrix in rows.items()}
        for name, v in scores.items():
            row = dict(profile=key, split=p, seconds=(n + 1) // 2, rule=name, groups=g)
            for lbl, a in [
                ("ba", v),
                ("vs_any", v - scores["any"]),
                ("vs_peak", v - scores["peak"]),
            ]:
                assert np.isfinite(a).all()
                lo, hi = np.percentile(a[1:], [2.5, 97.5])
                row[lbl] = round(float(a[0]), 5)
                row[lbl + "_lo"] = round(float(lo), 5)
                row[lbl + "_hi"] = round(float(hi), 5)
            results.append(row)
    return results


def verify(lib, key, p, n, pol, levels):
    import ctypes as c

    d, h, _, _ = inputs(key, p, n)
    active, confirmed = apply(h, levels, pol)
    z = h[:, -1].copy()
    low = levels["base"]
    expected = (z >= low).astype("u1") + active * 2 + confirmed * 4
    for lo, hi in zip(d.starts, d.ends, strict=True):
        for a in ev.alarms(np.arange(hi - lo) / 2 + 1, confirmed[lo:hi]):
            expected[lo + int((a.sent - 1) * 2)] += 8
    ids = np.repeat(np.arange(len(d.starts), dtype=np.int32), d.ends - d.starts)
    bits = np.empty(len(z), dtype="u1")
    high = levels.get(pol, np.inf)
    need = {"any": 1, "two": 2, "spaced": 2, "three": 3, "five": 5, "peak": n + 1}.get(
        pol, 3
    )
    lib.check_gate.argtypes = [
        c.c_void_p,
        c.c_void_p,
        c.c_int,
        c.c_float,
        c.c_float,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_void_p,
    ]
    size = lib.check_gate(
        z.ctypes.data,
        ids.ctypes.data,
        len(z),
        low,
        high,
        n,
        need,
        int(pol == "spaced"),
        bits.ctypes.data,
    )
    assert np.array_equal(bits, expected), (key, p, n, pol)
    return len(z), size


def tags(levels):
    """Descriptive label overlaps only. No thresholds are fitted here."""
    with np.load(ARCHIVE / "dog-cascade-v1/results/fresh_truth.npz") as data:
        assert np.array_equal(data["y"], clips("fresh").y)
        rows = []
        for n in LENGTHS:
            d, h, y, full = inputs("home", "fresh", n)
            cat = d.history(data["Cat"], n, False).any(axis=1)
            speech = d.history(data["Speech"], n, False).any(axis=1)
            for pol in policy_names(n):
                present, _ = apply(h, levels["home"][str(n)], pol)
                for name, mask in [
                    ("cat", cat),
                    ("speech", speech),
                    ("neither", ~(cat | speech)),
                    ("no_cat", ~cat),
                ]:
                    background = full & ~y & mask
                    fp = int((background & present).sum())
                    negatives = int(background.sum())
                    rows.append(
                        dict(
                            seconds=(n + 1) // 2,
                            rule=pol,
                            tag=name,
                            fp=fp,
                            negatives=negatives,
                            fpr=round(100 * fp / negatives, 5),
                        )
                    )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["freeze", "replay", "verify"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--library", type=Path)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "levels.json"
    if args.mode == "freeze":
        freeze(path)
        return
    levels = ba.read(path)
    if args.mode == "verify":
        import ctypes as c

        if not args.library:
            ap.error("--library is required")
        lib = c.CDLL(str(args.library.resolve()))
        total = 0
        for key in LOCK:
            for p in REPORT[key]:
                for n in LENGTHS:
                    for pol in policy_names(n):
                        count, size = verify(lib, key, p, n, pol, levels[key][str(n)])
                        total += count
        print("Decision tuples matched:", total, "state bytes:", size)
        return
    rows = []
    parts = {}
    for row, matrix in run(levels):
        rows.append(row)
        if row["split"] in TEST:
            group = (row["profile"], row["split"], row["seconds"] * 2 - 1)
            parts.setdefault(group, {})[row["rule"]] = matrix
    table(out / "summary.csv", rows)
    table(out / "paired.csv", paired(parts))
    table(out / "tags.csv", tags(levels))
    print(len(rows), "policy/split comparisons")


if __name__ == "__main__":
    main()
