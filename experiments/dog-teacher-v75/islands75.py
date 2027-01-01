"""Describe both runs of alarms and the spaces between them, at multiple score levels."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
STORE = Path("region75")
BRANCHES = {"b75": ("b55", ["valid"]), "w75": ("w55", ["cal", "weak"])}


def proposals(x, scene, n, style="main"):
    if len(scene) != len(n) or sum(n) != len(x) or n.min() < 1:
        raise ValueError("file layout")
    x = np.asarray(x, "f").clip(-10, 10)
    g = np.repeat(np.arange(len(n)), n)
    i = np.arange(len(g))
    first = n.cumsum() - n
    start = first[g]
    last = start + n[g] - 1
    left = x[(i - 1).clip(start, None)]
    right = x[(i + 1).clip(None, last)]
    s = x.mean(1)
    median = np.median(x, axis=1)
    all_values = np.column_stack([x, s, x.min(1), x.max(1), x.std(1), median])
    peak = np.maximum.reduceat(s, first)
    floor = np.minimum.reduceat(s, first)
    mean = np.add.reduceat(s, first) / n
    vote = (x > 0).mean(1)
    point = np.column_stack(
        [
            all_values,
            vote,
            scene[g],
            peak[g],
            floor[g],
            mean[g],
            np.maximum(left, right),
            np.minimum(left, right),
            x - np.maximum(left, right),
            x - np.minimum(left, right),
        ]
    )
    xlo, xhi = x.min(1), x.max(1)
    if style == "main":
        cases = [(s, v) for v in (-3.0, -1.5, 0.0, 1.5, 3.0)]
    elif style == "diverse":
        cases = [(median, 0.0), (xlo, 0.0), (xhi, 0.0), (xlo, -1.5), (xhi, 1.5)]
    else:
        raise ValueError(style)
    for signal, level in cases:
        pos = signal >= level
        st = np.flatnonzero(np.r_[True, (g[1:] != g[:-1]) | (pos[1:] != pos[:-1])])
        high = np.r_[st[1:], len(g)] - 1
        length = high - st + 1
        owner = np.repeat(np.arange(len(st)), length)
        file = g[st]
        if not np.array_equal(file[owner], g):
            raise ValueError("segment crossed file")
        beg = st[owner]
        end = high[owner]
        gl = np.maximum(st - 1, start[st])
        gr = np.minimum(high + 1, last[st])
        prior = np.minimum(s[gl], s[gr])
        following = np.maximum(s[gl], s[gr])
        a = np.minimum.reduceat(all_values, st)
        b = np.maximum.reduceat(all_values, st)
        c = np.add.reduceat(all_values, st) / length[:, None]
        d = x[st]
        e = x[high]
        edge = (st == start[st]).astype(int) + (high == last[st]).astype(int)
        reg = np.column_stack(
            [
                np.full(len(st), level),
                pos[st],
                length,
                edge,
                length / n[file],
                scene[file],
                peak[file],
                floor[file],
                mean[file],
                a,
                b,
                c,
                b - a,
                np.minimum(d, e),
                np.maximum(d, e),
                prior,
                following,
                a[:, 5] - prior,
                b[:, 5] - following,
                peak[file] - b[:, 5],
                c[:, 5] - mean[file],
            ]
        )
        dist = np.minimum(i - beg, end - i)
        aux = np.column_stack(
            [
                dist,
                dist / length[owner],
                s - a[owner, 5],
                s - b[owner, 5],
                s - c[owner, 5],
                signal - s,
            ]
        )
        yield st, owner, reg.astype("f"), np.column_stack([point, aux]).astype("f")


def pooled(x, scene, n, style):
    result = []
    for st, owner, m, v in proposals(x, scene, n, style):
        if not result:
            result.append(v[:, :-6])
        result.extend([m[owner], v[:, -6:]])
    return np.column_stack(result)


def aggregate(x, scene, n, y, w, style):
    row = []
    for st, owner, v, _ in proposals(x, scene, n, style):
        length = np.bincount(owner)
        count = np.add.reduceat(y.astype(int), st)
        target = np.where(count == 0, 0, np.where(count == length, 2, 1))
        weight = w[st] * length**0.5
        row.append((v, target, weight))
    return [np.concatenate(q) for q in zip(*row, strict=True)]


def votes(x, scene, n, style, models):
    probs = []
    pure = []
    for _, owner, v, _ in proposals(x, scene, n, style):
        p = np.mean([m.predict(v, num_threads=2) for m in models], 0)[owner]
        if p.shape != (len(x), 3) or not np.allclose(p.sum(1), 1.0):
            raise ValueError("class")
        raw = x.mean(1).clip(-10, 10)
        probs.append(p[:, 2] + p[:, 1] / (1 + np.exp(-raw)))
        pure.append(p[:, 2] - p[:, 0])
    a = np.mean(probs, 0).clip(1.0e-5, 1 - 1.0e-5)
    return np.log(a / (1.0 - a)), np.mean(pure, 0)


def prove():
    rng = np.random.default_rng(75)
    n = np.array([1, 2, 7, 19, 23, 4, 3])
    x = rng.normal(0, 3, (n.sum(), 5))
    x[:4] = 0.0
    y = rng.random(n.sum()) > 0.5
    q = rng.normal(size=len(n))
    checks = {}
    for style in ("main", "diverse"):
        a = pooled(x, q, n, style)
        alone = np.vstack(
            [
                pooled(v, q[i : i + 1], n[i : i + 1], style)
                for i, v in enumerate(np.split(x, n.cumsum()[:-1]))
            ]
        )
        np.testing.assert_array_equal(alone, a)
        reverse = pooled(x[::-1], q[::-1], n[::-1], style)[::-1]
        np.testing.assert_allclose(reverse, a, rtol=1.0e-5, atol=1.0e-5)
        v, t, w = aggregate(x, q, n, y, np.ones(len(y)), style)
        j = 0
        for _, owner, row, _ in proposals(x, q, n, style):
            for i, z in enumerate(row):
                sel = owner == i
                target = int(y[sel].any()) + int(y[sel].all())
                if target != t[j] or sel.sum() != int(z[2]):
                    raise ValueError("label")
                j += 1
        if j != len(t):
            raise ValueError("segments")
        checks[style] = dict(segments=j, columns=a.shape[1])
    return checks


if __name__ == "__main__":
    print(prove(), flush=True)
