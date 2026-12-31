"""Behavioral checks with synthetic examples and no downloaded data."""

import unittest

import numpy as np
from decode_events import from_frames
from event_metrics import match
from events import DIM, Clip, peaks, pool_matrix
from frames import HOP, acoustic, grid
from notifications import notifications
from targets import prepare, union, wins
from train_events import examples


class Segments(unittest.TestCase):
    def test_crossing_multiple_windows_is_one_positive(self):
        x = np.zeros((50, DIM), "f2")
        c = Clip("synthetic", 32000, x, np.full(200, -60.0))
        events = [(0.71, 1.22)]
        self.assertEqual(wins(events, 32000).sum(), 3)
        ex = examples([c], [events], 101)[0]
        self.assertEqual(ex.y.sum(), 1)
        np.testing.assert_allclose(ex.pool[0, :4].sum(1), 1, atol=1e-6)

    def test_keep_distinct_bouts(self):
        self.assertEqual(
            union([(0.1, 0.25), (0.2, 0.4), (0.4, 0.7), (0.95, 1)]),
            [(0.1, 0.4), (0.4, 0.7), (0.95, 1)],
        )
        q = np.r_[np.ones(5), np.zeros(2), np.ones(5)]
        self.assertEqual(from_frames(q, 0.5, 4, 1, 0, 0.47), [(0.0, 0.2), (0.28, 0.47)])
        self.assertEqual(notifications([(0.0, 0.2), (0.28, 0.47)]), [(0.0, 0.47)])

    def test_clipped_context(self):
        w = pool_matrix([(0, 0.084), (0.061, 0.12)], 3)
        np.testing.assert_allclose(
            w[0, 0], np.array([0.04, 0.04, 0.004]) / 0.084, atol=1.0e-6
        )
        self.assertFalse(w[0, 4].any())
        self.assertFalse(w[1, 5].any())
        with self.assertRaises(ValueError):
            pool_matrix([(0.05, 0.05)], 3)

    def test_no_duplicate_or_lost_frames_at_block_edges(self):
        for length in (1, 639, 640, 641, 160000, 160001, 288000, 288001, 768123):
            w = np.arange(length, dtype="f")
            index = []
            for a, g, s in grid(w):
                index.extend(range(g.start, g.stop))
                np.testing.assert_array_equal(a[::HOP][s], w[::HOP][g])
            self.assertEqual(index, list(range(len(w[::HOP]))))
            self.assertEqual(acoustic(w).shape, (len(index), 4))
        w = pool_matrix([(8.0, 11.7)], 300)
        self.assertTrue(w[0, 0, 224] > 0 and w[0, 0, 225] > 0)

    def test_one_to_one(self):
        self.assertEqual(match([(0.0, 1.0)], [(0.0, 0.5), (0.5, 1.0)], 0.5), 1)
        self.assertEqual(match([(0.0, 0.5), (0.5, 1.0)], [(0.0, 1.0)], 0.5), 1)
        self.assertEqual(match([(0.0, 1.0)], [(1.0, 2.0)], 0.3), 0)
        self.assertEqual(match([], [], 0.5), 0)

    def test_no_eval_supervision(self):
        for p in ("test", "fresh"):
            with self.assertRaises(ValueError):
                prepare(p)

    def test_silence(self):
        c = Clip(
            "silent", 16000, np.zeros((25, DIM)), acoustic(np.zeros(16000)).reshape(-1)
        )
        self.assertEqual(peaks(c), [])


if __name__ == "__main__":
    unittest.main()
