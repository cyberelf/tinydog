"""Invariant tests that do not require the original recordings or retest labels."""

import unittest

import numpy as np
import torch
from audio4 import HOP, SR, chunks
from backbone import Encoder
from choose5 import options
from evaluate import near
from front5 import Front
from learn5 import dense, losses
from metrics import choose, report
from model5 import LastBlock
from prep import coverage


class TestDetector(unittest.TestCase):
    def test_coverage(self):
        for events, start, expected in [
            ([(0, 1)], 1, 0),
            ([(1, 2)], 0, 0),
            ([(0, 0.1), (0.04, 0.5)], 0, 0.5),
            ([(0.998, 2)], 0, 0.002),
            ([(0.5, 0.6), (0.7, 0.9)], 0, 0.3),
        ]:
            seconds, frames = coverage(events, start)
            self.assertAlmostEqual(seconds, expected)
            self.assertEqual(bool(frames.any()), expected > 0)

    def test_context(self):
        for n in (
            1,
            15999,
            16000,
            20001,
            23999,
            24000,
            159999,
            160000,
            168000,
            312600,
            3919999,
        ):
            arr = np.arange(n, dtype="f")
            ids = []
            for x, start, slots, length in chunks(arr):
                for j in slots:
                    idx = j + start
                    ids.append(idx)
                    part = arr[idx * HOP : idx * HOP + SR]
                    np.testing.assert_array_equal(
                        part, x[j * HOP : j * HOP + len(part)]
                    )
            self.assertEqual(ids, list(range(max(1, (n - SR) // HOP + 1))))

    def test_file_cut(self):
        t = {
            "y": np.array([1, 0, 0, 1, 0], bool),
            "paths": np.array(["a", "b", "b", "b", "c"]),
            "offsets": np.arange(5) * HOP,
        }
        self.assertEqual(near(t).tolist(), [False, False, True, False, False])

    def test_direction(self):
        frames = np.zeros((3, 100), dtype="u1")
        frames[0, :5] = 1
        d = {
            "paths": ["clip"],
            "ix": np.array([[0, 0, 0], [0, 1, 8000], [0, 2, 16000]]),
            "frames": frames,
        }
        target = torch.tensor(dense(d))
        self.assertEqual(target[0, :3].tolist(), [1, 0, 0])
        self.assertEqual(target[0, 57:60].tolist(), [1, 1, 0])
        a = torch.zeros(1, 19, requires_grad=True)
        value = losses((a, torch.zeros(1, 500), torch.zeros(1, 19)), target, True)
        value.backward()
        self.assertTrue(a.grad[0, 0] < 0 < a.grad[0, 1])
        self.assertEqual(a.grad[0, 3:].abs().max().item(), 0)

    def test_threshold(self):
        y = np.array([1, 0, 1, 0], bool)
        z = np.array([0.7, 0.6, 0.6, 0.2], dtype="f")
        m = choose(z, y)
        q = report(z, y, m["threshold"])
        self.assertEqual((q["tp"], q["fp"], q["fn"]), (2, 1, 0))
        self.assertLess(m["balanced"], 0.95)
        v = options(z, y)
        self.assertEqual(v["precision95"]["recall"], 0.5)
        self.assertLess(v["recall95"]["precision"], 0.95)

    def test_pretrained(self):
        wave = np.random.default_rng(986).normal(0, 0.06, (1, 160000)).astype("f")
        for key in ("atst", "passt"):
            front = Front(key)
            with torch.no_grad():
                a = torch.from_numpy(front(wave)).float()[:, 250:]
                full = Encoder(key)(wave).astype("f")
                orig = LastBlock(key, False)
                z = torch.cat(orig(a), -1).numpy()
            cosine = np.sum(z * full, -1) / np.maximum(
                1e-8, np.linalg.norm(z, axis=-1) * np.linalg.norm(full, axis=-1)
            )
            self.assertGreater(cosine.mean(), 0.99999)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
