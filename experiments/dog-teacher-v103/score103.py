"""Source-disjoint alarm calibration on held-out development streams."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from cache11 import index
from clean14 import usable
from data86 import get
from event102 import (
    GAP,
    EPS,
    FAST,
    LIMIT,
    groups,
    clipped,
    alarms,
    count_file,
    summarize,
)
from learn13 import refs
from rank28 import splits
from rolling103 import DEV, RES, STEP, SR, TMP, ends, load


@dataclass
class Data:
    part: str
    n: np.ndarray
    cnt: np.ndarray
    g: np.ndarray
    starts: np.ndarray
    times: np.ndarray
    truth: list
    fold: np.ndarray
    events: np.ndarray
    delay: np.ndarray
    per: np.ndarray


def build(part, n, cnt, raw, fold):
    g = np.repeat(np.arange(len(n)), cnt)
    starts = cnt.cumsum() - cnt
    times = np.minimum((np.arange(len(g)) - starts[g] + 1) * STEP, n[g]) / SR
    if not np.array_equal((n + STEP - 1) // STEP, cnt):
        raise ValueError("incomplete tick grid")
    truth = [
        clipped(dict(samples=count, reference=t))
        for count, t in zip(n, raw, strict=True)
    ]
    episodes = [groups(r) for r in truth]
    per = np.array([len(x) for x in episodes])
    delay = np.full(len(g), np.inf)
    events = np.full(len(g), -1, dtype=int)
    num = 0
    for i, e in enumerate(episodes):
        ids = np.arange(starts[i], starts[i] + cnt[i])
        for r in e:
            dt = times[ids] - r[0][0]
            sel = (dt > EPS) & (dt <= LIMIT + EPS)
            if np.any(events[ids[sel]] != -1):
                raise ValueError("two matches")
            events[ids[sel]] = num
            delay[ids[sel]] = dt[sel]
            num += 1
    if not (len(n) == len(fold) and num == per.sum()):
        raise ValueError("layout")
    return Data(part, n, cnt, g, starts, times, truth, fold, events, delay, per)


def development(part):
    if part not in DEV:
        raise ValueError("development only")
    n, cnt, prob, emb = load(part)
    raw = [r[1] for r in index(part)["files"]]
    if not np.array_equal(n, raw):
        raise ValueError("input")
    if part == "valid":
        fold = splits(part)[0][0]
        truth = [r["broad"] for r in refs(part)]
        assert np.all(usable(part))
    else:
        q = next(
            q
            for q in get()
            if q.title == ("history" if part == "anonymous72" else "cal")
        )
        fold = np.full(len(n), -1)
        fold[q.mask] = q.fold
        truth = (
            json.loads(Path("local72/events.json").read_text())
            if part == "anonymous72"
            else [r["broad"] for r in refs(part)]
        )
    d = build(part, n, cnt, truth, fold)
    if set(fold[fold >= 0]) != {0, 1, 2, 3, 4}:
        raise ValueError("folds")
    return d, prob, emb


def rates(d, x, compute=0.0):
    pos = np.flatnonzero(x)
    file = d.g[pos]
    is_new = np.r_[True, np.diff(file) > 0] if len(file) else np.zeros(0, bool)
    if len(pos) > 1:
        is_new[1:] |= d.times[pos[1:] - 1] - d.times[pos[:-1]] >= GAP - EPS
    k = pos[is_new]
    within = d.delay[k] + compute <= LIMIT + EPS
    pair = k[within]
    if len(np.unique(d.events[pair])) != len(pair):
        raise ValueError("duplicate event")

    def counts(z):
        return np.bincount(d.g[z], minlength=len(d.n))

    early = pair[d.delay[pair] + compute <= FAST + EPS]
    return np.column_stack([counts(pair), counts(k), d.per, counts(early)])


def detailed(d, mask, compute=0.0, flush=True):
    rows = []
    for i in np.flatnonzero(d.fold >= 0):
        stop = d.starts[i] + d.cnt[i] - int((not flush) and bool(d.n[i] % STEP))
        ix = slice(d.starts[i], stop)
        events = alarms(d.times[ix], mask[ix], compute=compute)
        rows.append(count_file(d.truth[i], d.n[i] / SR, events))
    m = summarize(rows)
    if flush:
        a = rates(d, mask, compute)[d.fold >= 0].sum(0)
        if list(a) != [m[k] for k in ("matched", "alarms", "episodes", "fast")]:
            raise ValueError("independent timing mismatch")
    return m


def choose(x, c):
    tp, found, positive, fast = x.T.astype("d")
    p = tp / found.clip(1)
    r = tp / positive.clip(1)
    a = fast / positive.clip(1)
    quality = np.minimum(np.minimum(p, r), a * (0.95 / 0.9))
    idx = np.lexsort((-abs(c), 2 * tp / (found + positive).clip(1), quality))[-1]
    return float(c[idx])


def validate(d, z, cuts):
    if len(z) != len(d.g) or not np.isfinite(z).all():
        raise ValueError("output")
    matrix = np.stack([rates(d, z >= c) for c in cuts])
    selected = []
    mask = np.zeros(len(z), bool)
    for j in range(5):
        fit = (d.fold != j) & (d.fold >= 0)
        c = choose(matrix[:, fit].sum(1), cuts)
        hold = d.fold[d.g] == j
        mask[hold] = z[hold] >= c
        selected.append(c)
    full = choose(matrix[:, d.fold >= 0].sum(1), cuts)
    row = detailed(d, mask)
    row.update(
        cuts=selected,
        full_cut=full,
        no_flush=detailed(d, mask, flush=False),
        plus_50ms=detailed(d, mask, compute=0.05),
    )
    return row, mask


def basic(d, prob):
    t = np.log(prob.clip(1.0e-8, 1)) - np.log1p(-prob.clip(0, 1 - 1.0e-6))
    x = t[:, 69:76].max(1)
    other = t[:, 76:81].max(1)
    prev = np.maximum(np.arange(len(x)) - 1, d.starts[d.g])
    both = np.minimum(x, x[prev])
    # At the first tick no prior confirmation exists.
    both[d.starts] = -50
    return dict(dog=t[:, 69], voice=x, confirmed=both, contrast=x - 0.3 * other)


def grade(d, scores, stage, root=RES, cache=TMP, cuts=None):
    out = {}
    rows = {}
    if cuts is None:
        cuts = np.arange(-10.0, 6.01, 0.25)
    for name, x in scores.items():
        row, mask = validate(d, x, cuts)
        out[name] = row
        rows[name] = mask
        a = row["metrics"]
        print(
            d.part,
            name,
            a["tp"],
            a["fp"],
            a["fn"],
            row["fast"],
            round(a["precision"], 4),
            round(a["recall"], 4),
            round(row["within_500ms"], 4),
            flush=True,
        )
    (root / f"{stage}_{d.part}.json").write_text(
        json.dumps(out, allow_nan=False, indent=2) + "\n"
    )
    np.savez(cache / f"{stage}_{d.part}.npz", **rows)
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=DEV)
    args = ap.parse_args()
    for p in args.parts:
        d, prob, _ = development(p)
        grade(d, basic(d, prob), "basic103")
