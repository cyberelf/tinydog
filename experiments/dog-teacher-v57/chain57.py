"""Infer consistent adjacent half-window pairs without double-counting a shared cell."""

from itertools import product

import numpy as np
from scipy.special import log_softmax, logsumexp


def potential(logits, weight=1.0):
    x = log_softmax(logits, axis=-1).reshape(*logits.shape[:-1], 2, 2)
    if x.ndim != 4:
        raise ValueError("batch,time,4 expected")
    # With consistent pair probabilities divide by the probability of the
    # shared binary state. Otherwise use the geometric mean of its two estimates.
    s = 0.5 * (
        np.logaddexp.reduce(x[:, :-1], axis=2) + np.logaddexp.reduce(x[:, 1:], axis=3)
    )
    x[:, 1:] -= weight * s[:, :, :, None]
    return x


def smooth(logits, weight=1.0, map_path=False):
    x = potential(logits, weight)
    count, n = x.shape[:2]
    a, b = np.zeros((2, count, n + 1, 2))
    if map_path:
        hist = np.empty((count, n, 2), np.int32)
    for i in range(n):
        m = x[:, i] + a[:, i, :, None]
        if map_path:
            hist[:, i] = m.argmax(1)
            a[:, i + 1] = m.max(1)
        else:
            a[:, i + 1] = np.logaddexp.reduce(m, axis=1)
            b[:, -i - 2] = np.logaddexp.reduce(
                x[:, -i - 1] + b[:, -i - 1, None, :], axis=2
            )
    if map_path:
        end = a[:, -1].argmax(1)
        result = np.empty((count, n), np.int32)
        for i in range(n - 1, -1, -1):
            start = hist[np.arange(count), i, end]
            result[:, i] = 2 * start + end
            end = start
        return result
    z = x + a[:, :-1, :, None] + b[:, 1:, None, :]
    return log_softmax(z.reshape(count, n, 4), axis=-1)


def logit(z):
    return np.logaddexp.reduce(z[..., 1:], axis=-1) - z[..., 0]


def decode(logits, n):
    joint = np.empty_like(logits)
    naive = np.empty_like(logits)
    path = np.empty(len(logits), bool)
    st = n.cumsum() - n
    if n.sum() != len(logits) or not (n > 0).all():
        raise ValueError("wrong number of windows")
    for l in np.unique(n):
        idx = st[n == l, None] + np.arange(l)
        z = logits[idx]
        joint[idx] = smooth(z)
        naive[idx] = smooth(z, 0.0)
        path[idx] = smooth(z, map_path=True) > 0
    y = logit(joint)
    return {
        "local": logit(logits),
        "joint": y,
        "naive": logit(naive),
        "sequence": np.where(path, 1.0, -1.0) * np.abs(y),
    }


def proof():
    rng = np.random.default_rng(5701)
    count = 0
    for n in range(1, 9):
        for w in (0.0, 1.0):
            v = rng.normal(size=(13, n, 4)) * 3
            p = smooth(v, w)
            cells = np.array(list(product((0, 1), repeat=n + 1)))
            idx = 2 * cells[:, :-1] + cells[:, 1:]
            px = potential(v, w).reshape(13, n, 4)
            joint = px[:, np.arange(n), idx].sum(-1)
            true = np.stack(
                [
                    np.stack(
                        [logsumexp(joint[:, j == k], axis=1) for k in range(4)], -1
                    )
                    for j in idx.T
                ],
                1,
            )
            np.testing.assert_allclose(p, log_softmax(true, axis=-1), atol=1e-9)
            np.testing.assert_array_equal(smooth(v, w, True), idx[joint.argmax(-1)])
            np.testing.assert_allclose(
                p,
                smooth(v[:, ::-1, :][:, :, [0, 2, 1, 3]], w)[:, ::-1, :][
                    :, :, [0, 2, 1, 3]
                ],
                atol=1e-9,
            )
            independent = rng.normal(size=(13, n + 1))
            u = np.stack(
                [
                    np.zeros_like(independent[:, :-1]),
                    independent[:, 1:],
                    independent[:, :-1],
                    independent[:, 1:] + independent[:, :-1],
                ],
                -1,
            )
            np.testing.assert_allclose(smooth(u), log_softmax(u, axis=-1), atol=1e-9)
            count += len(v)
    print("posterior, reversal, independent limit, MAP vs enumeration", count)


if __name__ == "__main__":
    proof()
