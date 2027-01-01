"""Exact inference for a latent chain of 500 ms cells observed through 1 s windows."""

from itertools import product

import numpy as np


def union(u, v):
    return np.logaddexp(np.logaddexp(u, v), u + v)


def message(v, b):
    # Log odds sent across one window to its other half.
    return b + np.logaddexp(v, 0.0) - np.logaddexp(v + b, 0.0)


def posterior(h, w):
    h = np.asarray(h, dtype=float)
    w = np.asarray(w, dtype=float)
    if h.ndim != 2 or h.shape != (len(w), w.shape[1] + 1):
        raise ValueError("length")
    a, b = h.copy(), h.copy()
    for i in range(w.shape[1]):
        a[:, i + 1] += message(a[:, i], w[:, i])
        b[:, -i - 2] += message(b[:, -i - 1], w[:, -i - 1])
    return w + union(a[:, :-1], b[:, 1:])


def map_sequence(h, w):
    """Return the highest likelihood sequence of OR decisions."""
    n, l = w.shape
    cur = np.stack([np.zeros(n), h[:, 0]], 1)
    history = []
    for k in range(l):
        u = cur[:, :, None] + w[:, k, None, None] * np.array([[0.0, 1.0], [1.0, 1.0]])
        history.append(u.argmax(1))
        cur = u.max(1)
        cur[:, 1] += h[:, k + 1]
    end = cur.argmax(1)
    out = np.empty_like(w, dtype=bool)
    for k in reversed(range(l)):
        last = history[k][np.arange(n), end]
        out[:, k] = np.logical_or(last, end)
        end = last
    return out


def impossible(z):
    return np.count_nonzero(z[:, 1:-1] & ~z[:, :-2] & ~z[:, 2:])


def proof():
    rng = np.random.default_rng(5003)
    cases = 0
    for size in range(1, 9):
        cells = np.asarray(list(product([0, 1], repeat=size + 1)))
        wins = np.logical_or(cells[:, :-1], cells[:, 1:])
        assert not impossible(wins)
        possible = set(map(tuple, wins.tolist()))
        for word in product([0, 1], repeat=size):
            assert (word in possible) == (
                not impossible(np.array(word, dtype=bool)[None])
            )
        h = rng.normal(0, 3, (17, size + 1))
        w = rng.normal(0, 4, (17, size))
        score = h @ cells.T + w @ wins.T
        assert np.array_equal(map_sequence(h, w), wins[score.argmax(1)])
        emp = np.column_stack(
            [
                np.logaddexp.reduce(score[:, a], axis=1)
                - np.logaddexp.reduce(score[:, ~a], axis=1)
                for a in wins.T
            ]
        )
        assert np.allclose(posterior(h, w), emp, atol=1.0e-10, rtol=0.0)
        assert np.allclose(posterior(h[:, ::-1], w[:, ::-1]), emp[:, ::-1])
        assert np.allclose(posterior(h, w * 0), union(h[:, :-1], h[:, 1:]))
        cases += len(h)
    print(
        "brute force, intervals of 1-8 windows, MAP and all individual marginals", cases
    )


if __name__ == "__main__":
    proof()
