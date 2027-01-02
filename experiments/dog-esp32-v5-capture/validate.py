"""Compare native V5 PCM inference, the wire protocol and saved clip boundaries."""

import ctypes
import json
import tempfile
import wave
from pathlib import Path

import numpy as np

from offline import THRESHOLDS, transport
from pcm import T, replay
from receive import CONFIRMED, HOP, NOTIFY, RATE, SCORED, Files, Receiver


class Memory:
    def __init__(self):
        self.clips = []
        self.data = bytearray()

    def start(self, epoch, i):
        assert not self.data
        self.begin = i
        self.frames = []

    def block(self, i, flags, score, data):
        self.data.extend(data)
        self.frames.append((i, flags, score))

    def end(self, why):
        assert why == "complete"
        self.clips.append((self.begin * HOP, bytes(self.data), self.frames))
        self.data.clear()


def check(part, spot):
    d, h, _, _ = replay.inputs("home", part, 5)
    folder = T / "audio" / part
    z = np.fromfile(folder / "actual.f32", dtype="<f4")
    assert z.shape == h[:, -1].shape
    history = d.history(z, 5, -np.inf)
    intervals = replay.episodes(part)
    levels = replay.ba.read(replay.HERE / "results/levels.json")["home"]["5"]
    lib = ctypes.CDLL(str(T / "sim.so"))
    result = dict(
        recordings=len(d.starts),
        steps=len(z),
        max_score_diff=float(np.abs(z - h[:, -1]).max()),
        samples=int(np.rint(d.sec * RATE).sum()),
        policies={},
    )
    raw = z >= levels["base"]
    for name, threshold in THRESHOLDS.items():
        assert threshold == levels.get(name, levels["base"])
        active, confirmed = replay.apply(history, levels, name)
        r = replay.report_stream(d, confirmed, raw)
        extra = dict(
            files=0,
            blocks=0,
            samples=0,
            saved_recordings=0,
            verified_wavs=0,
            complete=0,
            cut_front=0,
            cut_tail=0,
            cut_both=0,
            missed=0,
            short_kept=0,
            alerts=0,
        )
        for i, (lo, hi, dur) in enumerate(zip(d.starts, d.ends, d.sec, strict=True)):
            pcm = (folder / f"{i}.pcm").read_bytes()
            assert len(pcm) == round(dur * RATE) * 2
            wire = transport(lib, pcm, z[lo:hi].tobytes(), name)
            sink = Memory()
            receiver = Receiver(sink)
            for j in range(0, len(wire), 2987):
                receiver.feed(wire[j : j + 2987])
            receiver.finish()
            assert not receiver.errors
            times = np.arange(hi - lo) / 2 + 1
            want = replay.captured(times, raw[lo:hi], confirmed[lo:hi], dur)
            alarms = [
                round(a.sent * 2) - 1 for a in replay.ev.alarms(times, confirmed[lo:hi])
            ]
            assert len(sink.clips) == len(want)
            extra["files"] += len(want)
            extra["saved_recordings"] += int(bool(want))
            spans = []
            for (start, b, frames), (a, c) in zip(sink.clips, want, strict=True):
                assert (
                    round(a * RATE) == start
                    and b == pcm[start * 2 : round(c * RATE) * 2]
                )
                spans.append((start / RATE, (start + len(b) // 2) / RATE))
                extra["samples"] += len(b) // 2
                extra["blocks"] += len(frames)
                for k, bits, score in frames:
                    if bits & SCORED:
                        index = lo + k - 1
                        assert lo <= index < hi and z[index] == score
                        assert bool(bits & CONFIRMED) == confirmed[index]
                        assert bool(bits & NOTIFY) == (k in alarms)
                        extra["alerts"] += int(bool(bits & NOTIFY))
                    else:
                        assert k == 0 or lo + k - 1 >= hi
            for labels, idx in intervals[i]:
                if not confirmed[idx].any():
                    extra["missed"] += 1
                    continue
                a, c = labels[0][0], labels[-1][1]
                if any(s <= a + 1e-9 and e + 1e-9 >= c for s, e in spans):
                    extra["complete"] += 1
                    extra["short_kept"] += int(
                        len(labels) == 1 and c - a <= 0.350000001
                    )
                else:
                    first = any(s <= a + 1e-9 < e for s, e in spans)
                    last = any(s < c - 1e-9 <= e for s, e in spans)
                    extra[
                        "cut_tail"
                        if first and not last
                        else "cut_front"
                        if last and not first
                        else "cut_both"
                    ] += 1
            if want and extra["verified_wavs"] < 8:
                base = spot / f"{part}-{name}-{i}"
                files = Files(base)
                rx = Receiver(files)
                rx.feed(wire)
                rx.finish()
                assert files.total == len(want)
                for j, (_, b, _) in enumerate(sink.clips, 1):
                    with wave.open(str(base / f"clip-{j:05d}.wav"), "rb") as f:
                        assert (
                            f.getframerate() == RATE
                            and f.readframes(f.getnframes()) == b
                        )
                        extra["verified_wavs"] += 1
        assert extra["alerts"] == r["alarms"]
        assert (
            extra["complete"] == r["whole"]
            and extra["missed"] == r["episodes"] - r["covered"]
        )
        result["policies"][name] = {**r, **extra}
        print(part, name, extra, flush=True)
    return result


if __name__ == "__main__":
    import sys

    with tempfile.TemporaryDirectory(dir=T) as tmp:
        for p in sys.argv[1:]:
            (T / f"{p}-capture.json").write_text(
                json.dumps(check(p, Path(tmp)), indent=2) + "\n"
            )
