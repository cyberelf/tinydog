"""Learn a distribution over cuts in one recording. Include predict-none and predict-all."""

from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"


def posterior(raw, g, st):
    top = np.maximum.reduceat(raw, st)
    ex = np.exp(raw - top[g])
    return ex / np.add.reduceat(ex, st)[g]


def prefix(x, n):
    # Accumulate independently, including for non-integer scores.
    starts = n.cumsum() - n
    result = np.empty_like(x)
    for count in np.unique(n):
        ix = starts[n == count, None] + np.arange(count)
        result[ix] = np.cumsum(x[ix], axis=1)
    return result


class Cuts:
    def __init__(self, x, scene, n):
        x = x.astype("d")
        if len(x) != n.sum() or np.any(n <= 0) or len(scene) != len(n):
            raise ValueError("timeline")
        if not np.isfinite(x).all() or not np.isfinite(scene).all():
            raise ValueError("inputs")
        self.n = n
        self.raw = x.mean(1)
        cg = np.repeat(np.arange(len(n)), n)
        ix = np.lexsort((-self.raw, cg))
        # Scores in a tie must always change state jointly.
        z = self.raw[ix]
        self.order = ix
        self.edges = n.cumsum() - n
        valid = np.r_[True, (np.diff(cg) != 0) | (np.diff(z) != 0)]
        u = np.flatnonzero(valid)
        sizes = np.diff(np.r_[u, len(ix)])
        k0 = np.repeat(u + sizes, sizes)
        last = k0 - 1
        # All legal cuts are just after some rank (or zero).
        cut = np.r_[self.edges, last[u] + 1]
        group = np.r_[np.arange(len(n)), cg[u]]
        order = np.lexsort((cut, group))
        cut, group = cut[order], group[order]
        self.group = group
        self.offset = cut - self.edges[group]
        self.st = np.flatnonzero(self.offset == 0)
        self.pos = np.cumsum(valid) + cg
        assert np.array_equal(group[self.pos], cg)
        assert np.array_equal(self.offset[self.pos], k0 - self.edges[cg])
        assert len(self.st) == len(n)
        a = self.offset
        b = n[group] - a

        # For derivatives and score recovery no data can cross the recording.
        def cumsum(v):
            result = prefix(v, n)[np.maximum(0, cut - 1)]
            result[self.st] = 0.0
            return result

        def expand(q):
            return np.repeat(
                np.add.reduceat(q, u, axis=0) / sizes[:, None], sizes, axis=0
            )

        score = z.clip(-9, 9)
        obs = x[ix].clip(-9, 9)
        rounded = expand(
            np.column_stack([score, expit(score), obs, obs.std(1), np.ptp(obs, axis=1)])
        )
        l = rounded[np.maximum(cut - 1, self.edges[group])]
        r = rounded[np.minimum(cut, self.edges[group] + n[group] - 1)]
        gap = l - r
        left = cumsum(rounded)
        total = np.add.reduceat(rounded, self.edges, axis=0)[group]
        right = total - left
        pa = left / np.maximum(1, a[:, None])
        pb = right / np.maximum(1, b[:, None])
        self.prior = cumsum(score)
        prev = self.prior - np.maximum.reduceat(self.prior, self.st)[group]
        mass = total[:, 1]
        dist = a - mass
        scene = scene.clip(-8, 8)[group]
        fixed = np.column_stack(
            [
                a == 0,
                b == 0,
                a,
                b,
                np.minimum(a, b),
                a / (a + b),
                prev,
                l[:, 0],
                r[:, 0],
                gap[:, 0],
                (l[:, 0] + r[:, 0]) / 2.0,
                pa[:, 0],
                pb[:, 0],
                pa[:, 0] - pb[:, 0],
                left[:, 1],
                right[:, 1],
                mass,
                dist,
                abs(dist),
                scene,
                scene * (a > 0),
                scene * a / (a + b),
                left[:, 0],
                right[:, 0],
            ]
        )
        # Count time transitions if we predict exactly the top k windows.
        # Each observed edge is active between its two endpoint ranks.
        back = np.empty_like(ix)
        back[ix] = self.pos
        valid_j = np.flatnonzero(np.diff(cg) == 0)
        lo = np.minimum(back[valid_j], back[valid_j + 1])
        hi = np.maximum(back[valid_j], back[valid_j + 1])
        jumps = np.cumsum(
            np.bincount(lo, minlength=len(cut)) - np.bincount(hi, minlength=len(cut))
        )
        active_first = self.offset >= self.offset[back[self.edges]][group]
        active_last = self.offset >= self.offset[back[self.edges + n - 1]][group]
        active_end = active_first.astype(float) + active_last
        orphan = np.maximum(a - (jumps + active_end), 0)
        temporal = np.column_stack(
            [
                jumps,
                active_end,
                (jumps + active_end) / 2,
                orphan,
                jumps / np.maximum(1, a),
            ]
        )
        self.features = {
            "compact": fixed,
            "all": np.column_stack([fixed, l, r, gap, pa, pb, pa - pb, temporal]),
        }
        if not all(np.isfinite(v).all() for v in self.features.values()):
            raise ValueError("nonfinite")

    def losses(self, y):
        # Each included positive fixes one miss. Each included negative adds a false alarm.
        v = y[self.order].astype(float)
        t = np.r_[0.0, np.cumsum(v)]
        base = self.edges[self.group]
        tp = t[base + self.offset] - t[base]
        fp = self.offset - tp
        fn = np.add.reduceat(v, self.edges)[self.group] - tp
        return fp, fn

    def probability(self, score):
        return posterior(score, self.group, self.st)

    def recover(self, score):
        # For a given rank, predict presence with the mass of cuts retaining the rank.
        p = self.probability(score)
        q = 1.0 - prefix(p, np.bincount(self.group))[self.pos - 1]
        v = np.empty(len(q))
        v[self.order] = np.clip(q, 1e-5, 1.0 - 1e-5)
        return np.log(v) - np.log1p(-v)


class Loss:
    def __init__(self, c, y, weight, temp, ratio=1.0):
        fp, fn = c.losses(y)
        self.t = c.probability(-(ratio * fp + fn) / temp)
        self.c = c
        self.w = weight[c.group]

    def __call__(self, z, data=None):
        p = self.c.probability(z)
        return self.w * (p - self.t), self.w * (p * (1.0 - p)).clip(1e-5)

    def value(self, z):
        return -np.sum(self.w * self.t * np.log(self.c.probability(z)))


def proof():
    rng = np.random.default_rng(6501)
    count = 0
    for n in (np.array([1, 2, 5, 7]), np.array([19, 11, 1, 19, 2]), np.array([1])):
        x = rng.normal(size=(n.sum(), 5))
        s = rng.normal(size=len(n))
        y = rng.random(len(x)) > 0.45
        for a in [x, np.round(x), np.zeros_like(x)]:
            c = Cuts(a, s, n)
            z = rng.normal(size=len(c.group))
            loss = Loss(c, y, np.ones(len(n)), 0.65)
            g, h = loss(z)
            fp, fn = c.losses(y)
            out = c.recover(z)
            for i, lo in enumerate(c.edges):
                m = c.group == i
                b = Cuts(a[lo : lo + n[i]][::-1], s[i : i + 1], n[i : i + 1])
                np.testing.assert_allclose(
                    c.features["all"][m], b.features["all"], atol=1e-8
                )
                np.testing.assert_allclose(
                    b.recover(z[m])[::-1], out[lo : lo + n[i]], atol=1e-8
                )
                q = c.raw[lo : lo + n[i]]
                t = y[lo : lo + n[i]]
                for j in np.flatnonzero(m):
                    k = c.offset[j]
                    p = q >= (-np.sort(-q)[k - 1] if k else np.inf)
                    assert (
                        k == p.sum()
                        and fp[j] == (p & ~t).sum()
                        and fn[j] == (~p & t).sum()
                    )
                    count += 1
            for j, d in enumerate(np.eye(len(z)) * 1e-5):
                np.testing.assert_allclose(
                    (loss.value(z + d) - loss.value(z - d)) / 2e-5, g[j], atol=1e-6
                )
                np.testing.assert_allclose(
                    (loss(z + d)[0][j] - loss(z - d)[0][j]) / 2e-5, h[j], atol=1e-6
                )
    print(count, "cuts verified, ties, reversal, file isolation and gradients OK")


if __name__ == "__main__":
    proof()
