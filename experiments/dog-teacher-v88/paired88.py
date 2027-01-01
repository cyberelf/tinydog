"""Cluster bootstrap within each population, including repeat-vs-baseline differences."""

import json

import numpy as np
from check88 import RES, read, rebuild, reference

METRICS = ("precision", "recall", "f1")


def metric(x):
    a, b, c = np.moveaxis(x, -1, 0)
    return np.stack(
        [
            a / np.maximum(1, a + b),
            a / np.maximum(1, a + c),
            2 * a / np.maximum(1, 2 * a + b + c),
        ],
        axis=-1,
    )


def predictions(d, flips):
    z = {"v12": np.asarray(d["v12"], bool)}
    for k, v in flips.items():
        x = z["v12"].copy()
        x[v] = ~x[v]
        z[k] = x
    return z


def sample(y, group, bank, n=20000, seed=8803):
    groups, ix = np.unique(group, return_inverse=True)
    vals = []
    for z in bank.values():
        vals.append(
            np.stack(
                [np.bincount(ix, weights=x) for x in [y & z, ~y & z, y & ~z]], axis=1
            )
        )
    mat = np.stack(vals, axis=1)
    size = len(groups)
    draws = []
    rng = np.random.default_rng(seed)
    for i in range(0, n, 250):
        w = rng.integers(0, size, (min(250, n - i), size))
        draws.append(metric(mat[w].sum(1)))
    a = np.concatenate(draws)
    point = metric(mat.sum(0))
    out = dict(seed=seed, groups=size, draws=n, models={})
    names = list(bank)
    for j, k in enumerate(names):

        def interval(observed, values):
            lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
            return {
                name: dict(point=float(observed[i]), lo=float(lo[i]), hi=float(hi[i]))
                for i, name in enumerate(METRICS)
            }

        r = {"absolute": interval(point[j], a[:, j])}
        if j:
            r["minus_v12"] = interval(point[j] - point[0], a[:, j] - a[:, 0])
        out["models"][k] = r
    return out


def run():
    dif = read("changes")
    m = rebuild(dif)
    result = {}
    for part in ("fresh", "screened", "test"):
        p = "fresh" if part == "screened" else part
        d = reference(p)
        y = np.array(d["y"], bool)
        group = np.array(d["g"])
        sel = (
            ~np.array(d["overlap"], bool)
            if part == "screened"
            else np.ones(len(y), bool)
        )
        bank = predictions(d, dif[p])
        r = sample(y[sel], group[sel], {k: v[sel] for k, v in bank.items()})
        for k, b in r["models"].items():
            for name, t in b["absolute"].items():
                if t["point"] != m[part][k]["windows"][name]:
                    raise ValueError("bootstrap")
        result[part] = r
        print(part, r["models"]["v87"]["minus_v12"]["f1"], flush=True)
    dest = RES / "paired88.json"
    if dest.exists():
        if read("paired") != result:
            raise ValueError("bootstrap replication")
    else:
        dest.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    run()
