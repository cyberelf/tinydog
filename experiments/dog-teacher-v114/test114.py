"""Boundary tests. Uses no weights, external recordings, or network."""

import itertools
import unittest

import numpy as np
from frames import grid
from tables11 import dense_features
from targets import wins

from bouts114 import paired
from gate114 import candidates
from measures114 import bursts, counts, coverage, ranking_bound
from overlap114 import chunks, merge


class Tests(unittest.TestCase):
    def test_grid(self):
        for n in (1, 15999, 16000, 24000, 159999, 160000, 160001, 240000, 636377):
            x = np.arange(n, dtype="f")
            parts = [w[k.start * 640 : k.stop * 640] for w, g, k in grid(x)]
            np.testing.assert_array_equal(np.concatenate(parts)[:n], x)

    def test_edges(self):
        self.assertEqual(wins([(1, 1.01)], 32000).tolist(), [False, True, True])
        self.assertEqual(wins([(0, 0.5)], 32000).tolist(), [True, False, False])
        self.assertEqual(wins([(0, 0.01)], 8000).tolist(), [True])
        # V11 starts the second 1 s window at bin 12 (480 ms).
        x = np.arange(51, dtype="f")[:, None]
        peaks = dense_features(x, [("a", 32000, 0, 50), ("b", 640, 50, 51)])[:, 0]
        self.assertEqual(peaks.tolist(), [24, 36, 49, 50])

    def test_coverage(self):
        z = np.array([False, True, False])
        self.assertEqual(
            coverage([(0, 0.04), (0.04, 0.08), (0.08, 0.5)], z).tolist(),
            [False, True, False],
        )
        self.assertEqual(bursts(np.zeros(0, bool)), 0)
        self.assertEqual(bursts(np.array([1] + [0] * 12 + [1], bool)), 1)
        self.assertEqual(bursts(np.array([1] + [0] * 13 + [1], bool)), 2)

    def test_upstream(self):
        self.assertEqual(
            [chunks(n) for n in [160000, 160001, 239999, 240000]], [1, 2, 2, 3]
        )
        v = np.zeros((2, 156), dtype="f")
        v[0, 80] = 0.99
        v[1, 10] = 0.99
        v[1, 19] = 0.99
        v[1, -1] = 0.99
        self.assertEqual(merge(v, 176000), [(5.12, 5.696), (6.208, 6.272)])
        a = np.ones((1, 156), dtype="f")
        self.assertEqual(merge(a, 309), [(0, 309 / 16000)])

    def test_candidate_padding(self):
        prob = np.zeros(1001, "f")
        prob[50:75] = 0.1
        prob[375:391] = 0.1
        prob[690:700] = 0.1
        prob[-1] = 0.1
        # One second of silence after adding margins keeps two candidates apart.
        # 0.99 s joins the middle detections. Clip both ends to the waveform.
        self.assertEqual(
            candidates(prob, 160000), [[0, 28000], [44000, 128000], [144000, 160000]]
        )
        self.assertEqual(candidates(np.zeros(101), 16000), [])
        with self.assertRaises(ValueError):
            candidates(np.zeros(99), 16000)

    def test_bouts(self):
        # An intervening quiet gap isn't a hit. Exactly 1.5 s resets the bout.
        calls = [(0.1, 0.4), (0.9, 1), (2.5, 2.7)]
        self.assertEqual(paired(calls, [(0.4, 0.9)]), (0, 1, 2, 0))
        self.assertEqual(paired(calls, [(0.1, 2.7)]), (1, 0, 1, 0))
        self.assertEqual(paired(calls, [(0.2, 1), (2.5, 2.6)]), (2, 0, 0, 0))
        self.assertEqual(paired([], [(1, 1.1), (2.59, 2.6)]), (0, 1, 0, 1))
        self.assertEqual(paired([(1, 5), (1.1, 1.2)], [(3, 3.1)]), (1, 0, 0, 0))
        self.assertEqual(paired([(1, 5)], [(1, 1.1), (3, 3.1)]), (1, 1, 0, 0))

    def test_ranking_bounds(self):
        # Include ties and confirm that a certificate never excludes a feasible cut.
        rng = np.random.default_rng(114)
        for n, k in itertools.product([1, 20, 40, 101], [0, 2, 40]):
            y = np.arange(n + k) < n
            for z in (y.astype(float), rng.integers(0, 8, n + k), np.ones(n + k)):
                b = ranking_bound(y, z)
                possible = []
                for cut in np.unique(z):
                    tp, fp, fn, _ = counts(y, z >= cut)
                    if 100 * tp >= 95 * (tp + fn):
                        possible.append(int(fp))
                        self.assertLessEqual(
                            tp / (tp + fp), b["precision_upper_bound"] + 1e-8
                        )
                        if b["impossible"]:
                            self.assertLess(100 * tp, 95 * (tp + fp))
                self.assertEqual(min(possible), b["unavoidable_fp"])


if __name__ == "__main__":
    unittest.main()
