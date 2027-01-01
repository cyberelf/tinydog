"""Check 25 Hz, 10 Hz, whole-second, shifted, partial and very short windows."""

import numpy as np
from encode93 import group_mean
from time95 import FAMILY, LABELS, compare, families, pool, timed


def test():
    rng = np.random.default_rng(9511)
    samples = np.array(
        [
            1,
            319,
            640,
            1293,
            12011,
            15999,
            16000,
            16001,
            23999,
            24000,
            32011,
            87931,
            160000,
            937733,
        ]
    )
    lengths = np.maximum(1, (samples - 16000) // 8000 + 1)
    g = np.repeat(np.arange(len(lengths)), lengths)
    s = lengths.cumsum() - lengths
    for rate in [640, 1600]:
        off = np.r_[0, ((samples + rate - 1) // rate).cumsum()]
        x = rng.normal(size=off[-1]).astype("f")
        idx, w = timed(samples, off, g, s, rate)
        a, b, c = pool(x, idx, w)
        for i, ns in enumerate(samples):
            y = x[off[i] : off[i + 1]]
            ref = y.repeat(rate)[:ns]
            if rate == 640:
                short = group_mean(y[:, None], ns)[:, 0]
                exact = np.array(
                    [
                        z.mean(dtype="d")
                        for z in np.array_split(ref, np.arange(1600, ns, 1600))
                    ]
                )
                np.testing.assert_allclose(short, exact, rtol=2.0e-6, atol=4.0e-7)
            for j in np.flatnonzero(g == i):
                l = (j - s[i]) * 8000
                v = ref[l : l + 16000].astype("d")
                np.testing.assert_allclose(
                    [a[j], b[j], c[j]],
                    [v.max(), v.mean(), np.log(np.exp(v).mean())],
                    rtol=3.0e-6,
                    atol=4.0e-7,
                )
    f = families(np.ones((10, len(FAMILY)), "f"))
    assert f.shape == (10, len(LABELS))
    for voice in (False, True):
        for z in compare(f, voice).values():
            assert np.isfinite(z).all()
    print("passed", len(g), len(samples))


if __name__ == "__main__":
    test()
