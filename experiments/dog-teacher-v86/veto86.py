"""Take away all alerts in a recording only after a negative second opinion."""

from collections import Counter

import numpy as np
from data86 import RES, STORE, get
from learning import save


def reject(present, score, low, minimum):
    return (present >= minimum) & (score < low)


def compact(q, vals):
    n = np.bincount(q.file)
    pos = q.base >= 0
    hits = np.bincount(q.file, weights=pos).astype(int)
    # Never infer strong labels on weak positives.
    if q.y is None:
        tp = -np.ones(len(n), int)
        gt = tp.copy()
    else:
        tp = np.bincount(q.file, weights=pos & q.y).astype(int)
        gt = np.bincount(q.file, weights=q.y).astype(int)
    checks = {}
    for model, score in vals.items():
        for tag, low in (("confident", -1.5), ("likely", -0.5), ("all", 0.0)):
            for minimum in (1, 4, 6):
                key = f"{model}_{tag}_{minimum}"
                checks[key] = reject(hits, score, low, minimum)
    rows = Counter()
    uniq = {}
    for k, mask in checks.items():
        if np.any(mask & ~(hits > 0)):
            raise ValueError("no positive")
        t = tuple(np.flatnonzero(mask))
        uniq.setdefault(t, []).append(k)
    flags = list(uniq)
    for j in range(len(n)):
        veto = tuple(i for i, t in enumerate(flags) if j in t)
        rows[(int(q.label[j]), int(gt[j]), int(tp[j]), int(hits[j]), veto)] += 1
    table = {
        "rules": list(uniq.values()),
        "rows": [[m, *k] for k, m in sorted(rows.items())],
    }

    def measure(b):
        x = hits.copy()
        x[b] = 0
        out = dict(
            miss=int(np.sum(q.label & (x == 0))),
            false_files=int((~q.label & (x > 0)).sum()),
            false_windows=int(x[~q.label].sum()),
            removed=int((hits - x).sum()),
        )
        if q.y is not None:
            h = int(tp[~b].sum())
            out.update(tp=h, fp=int(x.sum()) - h, fn=int(gt.sum()) - h)
        return out

    out = {"base": measure(np.zeros(len(n), bool))}
    for k, b in checks.items():
        out[k] = measure(b)
    return out, table


def main():
    dev = get()
    out = {}
    tables = {}
    start = 0
    with np.load(STORE / "verify.npz") as f:
        vals = dict(f)
    for q in dev:
        end = start + len(q.label)
        out[q.title], tables[q.title] = compact(
            q, {k: v[start:end] for k, v in vals.items()}
        )
        start = end
    if any(len(v) != start for v in vals.values()):
        raise ValueError("length")
    save(out, RES / "changes86.json")
    save(tables, RES / "counts86.json")
    short = {}
    for k in out["cal"]:
        fp = sum(v[k]["false_windows"] for v in out.values())
        miss = sum(v[k]["miss"] for v in out.values())
        tp = sum(v[k].get("tp", 0) for v in out.values())
        other = sum(v[k].get("fp", 0) for v in out.values())
        short.setdefault((miss, fp, tp, other), []).append(k)
    for key, tags in sorted(short.items()):
        print(key, len(tags), tags[:3])


if __name__ == "__main__":
    main()
