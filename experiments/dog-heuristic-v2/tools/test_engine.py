"""Synthetic unit checks. No labels or external audio required."""

import numpy as np
from checks import probes
from dsp import expressions, raw


def reference(t, x):
    s = []
    for k in t:
        if k < 512:
            s.append(int(x[k]) if k < 256 else k - 256)
        else:
            b = s.pop()
            a = s.pop()
            s.append(
                [
                    (a + b) // 2,
                    abs(a - b),
                    min(a, b),
                    max(a, b),
                    max(0, a - b),
                    a * b // 256,
                    (256 + a - b) // 2,
                    min(255, a + b),
                    255 * a // (1 + a + b),
                ][k - 512]
            )
    assert len(s) == 1
    return s[0]


def run():
    x = probes().reshape(-1, 8000)
    f = raw(x)
    assert f.shape == (16, 25, 80) and f.max() <= 255
    rng = np.random.default_rng(444)
    for _ in range(234):
        i, t, j = rng.integers(16), rng.integers(25), rng.integers(64)
        d = ([*range(1, 33), *range(34, 65, 2), *range(68, 129, 4)])[j]
        frame = x[i, t * 320 : t * 320 + 320].astype(int)
        expected = 120 * abs(frame[d:] - frame[:-d]).sum() // (1 + abs(frame).sum())
        assert expected == f[i, t, j]
        for r in range(12):
            assert (
                f[i, t, 68 + r]
                == f[i, max(t - (1, 3, 8)[r // 4], 0), (64, 0, 6, 65)[r % 4]]
            )
    mat = np.vstack([f.reshape(-1, 80), rng.integers(0, 256, (500, 80), dtype="u1")])
    expr = [[0, 1, 512 + k, 511, 512 + j, 44, 520] for k in range(9) for j in range(9)]
    y = expressions(mat, expr)
    for j, t in enumerate(expr):
        assert np.array_equal(y[:, j], [reference(t, row) for row in mat])
    print(
        "Passed 234 random lag checks, 2808 temporal checks and 72900 expression checks."
    )


if __name__ == "__main__":
    run()
