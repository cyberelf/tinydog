"""Waveform alignment, non-overlap, streaming recovery, gate and end-of-input tests."""

import array
import ctypes
import os
import random
import tempfile
import unittest
import wave
from pathlib import Path

from offline import transport
from receive import HEADER, HOP, Files, Receiver


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(os.environ["CAPTURE_LIBRARY"])
        cls.audio = random.Random(11).randbytes(HOP * 100)

    def source(self, scores, extra=0):
        pcm = self.audio[: (len(scores) + 1) * HOP * 2 + 2 * extra]
        return pcm, transport(self.lib, pcm, array.array("f", scores).tobytes())

    def decode(self, wire):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "out"
            f = Files(folder)
            r = Receiver(f)
            pos = 0
            rng = random.Random(79)
            while pos < len(wire):
                n = rng.randrange(1, 8250)
                r.feed(wire[pos : pos + n])
                pos += n
            r.finish()
            clips = []
            for path in sorted(folder.glob("*.wav")):
                if ".partial." in path.name:
                    continue
                with wave.open(str(path), "rb") as stream:
                    self.assertEqual(stream.getparams()[:3], (1, 2, 16000))
                    clips.append(stream.readframes(stream.getnframes()))
            return clips, r.errors

    def test_tail(self):
        pcm, wire = self.source([-9] * 5 + [0] + [-9] * 9)
        self.assertEqual(self.decode(wire), ([pcm[16000:160000]], 0))

    def test_single_and_odd_eof(self):
        pcm, wire = self.source([0, -9], 739)
        self.assertEqual(self.decode(wire), ([pcm], 0))

    def test_three_votes(self):
        self.assertEqual(self.decode(self.source([-0.71, -9, -0.71])[1]), ([], 0))
        pcm, wire = self.source([-0.71, -9, -0.71, -9, -0.71])
        self.assertEqual(self.decode(wire), ([pcm], 0))

    def test_overlapping_and_disjoint(self):
        pcm, wire = self.source([0] + [-9] * 6 + [0] + [-9] * 11 + [0])
        self.assertEqual(self.decode(wire), ([pcm[: 12 * 16000], pcm[15 * 16000 :]], 0))

    def test_bad_stream(self):
        pcm, wire = self.source([0] + [-9] * 14)
        length = HEADER.size + 4 + 2 * HOP
        skip = HEADER.size + 4 + length
        changed = bytearray(wire)
        changed[skip + HEADER.size + 17] ^= 1
        for bad in (changed, wire[:-1], wire[:skip] + wire[skip + length :]):
            self.assertEqual(self.decode(bad)[0], [])
            clips, n = self.decode(bad + wire)
            self.assertEqual(clips, [pcm[: 5 * 16000]])
            self.assertGreater(n, 0)

    def test_gap(self):
        left = self.audio[: 10 * 16000 + 100]
        right = self.audio[11 * 16000 : 15 * 16000]
        scores = array.array("f", [0] * 9 + [-9] * 3)
        wire = transport(self.lib, left + right, scores.tobytes(), gap=len(left) // 2)
        self.assertEqual(self.decode(wire)[0], [])

    def test_long_wrap(self):
        pcm, wire = self.source([0] * 49)
        self.assertEqual(self.decode(wire), ([pcm], 0))


if __name__ == "__main__":
    unittest.main()
