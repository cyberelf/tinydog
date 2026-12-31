import csv
import subprocess

import numpy as np
from prepare import OUT, center, features, wave


def stimulus():
    rnd = 123
    waveform = []
    for _ in range(16000):
        rnd = (1664525 * rnd + 1013904223) % 2**32
        waveform.append((rnd >> 16) - 32768)
    return np.array(waveform, dtype=np.int16)


def test(si, zi):
    rows = list(csv.DictReader((OUT / "windows.csv").open()))
    a = np.random.default_rng(31).choice(
        [i for i, r in enumerate(rows) if int(r["split"]) > 0 and int(r["split"]) <= 5],
        size=128,
        replace=False,
    )
    signals = [stimulus()]
    for j in a:
        r = rows[j]
        start = int(r["offset"])
        x = wave(r["path"])
        x = center(x) if start < 0 else x[start : start + 16000]
        signals.append(
            np.pad(np.round(x * 32768).astype(np.int16), (0, 16000 - len(x)))
        )
    data = np.stack(signals)
    out = subprocess.check_output(["./check", str(si), str(zi)], input=data.tobytes())
    got = np.frombuffer(out, dtype="int8").reshape(-1, 49, 32)
    expect = np.clip(np.rint(features(data.astype("f") / 32768) / si) + zi, -128, 127)
    diff = np.abs(got - expect)
    assert diff.max() <= 1
    return dict(
        samples=len(data),
        max_diff=int(diff.max()),
        different=int((diff > 0).sum()),
        values=diff.size,
    )


if __name__ == "__main__":
    print(test(2 / 255, 0))
