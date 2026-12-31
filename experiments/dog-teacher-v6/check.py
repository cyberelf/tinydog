"""Re-run the deployed path from complete waveforms and verify timing, labels and frozen scores."""

import sys
import time

import numpy as np
import torch
from audio4 import HOP, SR, R, chunks, dump, signal
from decision import MODES
from evaluate import verify
from inference import Detector
from prep import home


def audit_audio(device):
    torch.set_num_threads(4)
    cfg = verify()
    net = Detector(device)
    # Source order only. Include a long file so that chunk overlap is also tested.
    summary = {}
    for k in ("test", "fresh"):
        z = dict(np.load(R / (k + "_scores.npz")))
        files = list(dict.fromkeys(z["paths"]))
        names = files[:7] + [max(files, key=lambda path: (z["paths"] == path).sum())]
        if k == "test":
            waves = {a: signal(a) for a in names}
        else:
            waves = {}
            for path, w in home(k):
                if path in names:
                    waves[path] = w
                if len(waves) == len(set(names)):
                    break
        assert set(waves) == set(names)
        worst = {v: 0.0 for v in MODES}
        changed = {v: 0 for v in MODES}
        elapsed = 0
        size = 0
        for path, w in waves.items():
            start = time.monotonic()
            predictions = net.scores(w)
            elapsed += time.monotonic() - start
            m = z["paths"] == path
            np.testing.assert_array_equal(z["offsets"][m], np.arange(m.sum()) * HOP)
            size += int(m.sum())
            for mode, q in predictions.items():
                t = cfg[mode]["threshold"]
                target = z[mode][m]
                worst[mode] = max(worst[mode], float(abs(q - target).max()))
                changed[mode] += int(((q >= t) != (target >= t)).sum())
        summary[k] = {
            "files": len(waves),
            "windows": size,
            "max_change": worst,
            "decisions_changed": changed,
            "audio_seconds": sum(len(w) / SR for w in waves.values()),
            "infer_seconds": elapsed,
        }
        print(device, k, summary[k], flush=True)
    dump(R / ("replay_" + device + ".json"), summary)


def tests():
    for n in [
        1,
        7999,
        8000,
        16000,
        23999,
        24000,
        123456,
        159999,
        160000,
        160001,
        177777,
        320000,
        555556,
    ]:
        x = np.zeros(n, "f")
        indices = [o + i for _, o, slots, _ in chunks(x) for i in slots]
        assert indices == list(range(max(1, 1 + (n - SR) // HOP)))
    from evidence import env

    data = np.arange(38).reshape(2, 19)
    v, _m, l, h = env(data, np.array([[0, 0], [0, 1], [1, 17], [1, 18]]))
    np.testing.assert_array_equal(v, [0, 1, 36, 37])
    np.testing.assert_array_equal(l, [0, 0, 36, 36])
    np.testing.assert_array_equal(h, [1, 1, 37, 37])
    from decision import clipview

    q, y, house = clipview(
        np.array([-0.1, 0.5, 0.6]),
        np.array([0, 1, 0]),
        np.array([1, 1, 0]),
        np.array(["a", "a", "b"]),
    )
    assert q.tolist() == [0.5, 0.6] and y.tolist() == [True, False]
    assert house.tolist() == [True, False]
    from metrics import curve, report

    v = np.array([1.0, 1.0, 0.0])
    t = np.array([1, 0, 1], bool)
    assert len(curve(v, t)[0]) == 2 and report(v, t, 1)["tp"] == 1
    print("timing, ties, context, pooling OK")


if __name__ == "__main__":
    tests()
    if len(sys.argv) > 1:
        audit_audio(sys.argv[1])
