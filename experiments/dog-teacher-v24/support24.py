"""Separate high, multiband correlation from matches dominated by a single tone.
This extra diagnostic never adds items back to training.
"""

import json

import numpy as np
from aligned24 import centers
from assets24 import RES, STORE
from cache11 import waves
from learning import save
from scipy.signal import fftconvolve


def measure():
    data, expected = centers()
    retrieved = {
        r["name"]
        for name in ["brief", "offset"]
        for r in json.loads((STORE / (name + "24.json")).read_text())
        if r["control"]
    }
    need = set(expected.values())
    refs = {
        (p, i): x.astype("d")
        for p in ["valid", "test"]
        for i, (_, x) in enumerate(waves(p))
        if (p, i) in need
    }
    observations = []
    for key, x, _ in data:
        name, n = key
        if n != 3072:
            continue
        y = refs[expected[key]]
        x = x.astype("d")
        x -= x.mean()
        norm = np.r_[0.0, np.cumsum(y * y)]
        dc = np.r_[0.0, np.cumsum(y)]
        power = norm[n:] - norm[:-n] - (dc[n:] - dc[:-n]) ** 2 / n
        corr = fftconvolve(y, x[::-1], mode="valid") / np.sqrt(
            np.maximum(1.0e-14, (x @ x) * power)
        )
        j = int(np.argmax(abs(corr)))
        v = y[j : j + n]
        a, b = [
            np.fft.rfft(np.hanning(n) * z)
            for z in [x, np.sign(corr[j]) * (v - v.mean())]
        ]
        hz = np.arange(len(a)) * 16000 / n
        limits = [75, 320, 660, 1320, 2640, 6600]
        bands = []
        for lo, hi in zip(limits[:-1], limits[1:]):
            ok = (hz >= lo) & (hz < hi)
            power = np.linalg.norm(a[ok]) * np.linalg.norm(b[ok])
            bands.append(power > 1.0e-7 and np.vdot(a[ok], b[ok]).real > 0.76 * power)
        z = abs(a) ** 2
        concentration = np.convolve(z, np.ones(7), mode="valid").max() / max(
            z.sum(), 1e-14
        )
        observations.append(
            (
                int(name in retrieved),
                float(abs(corr[j])),
                sum(bands),
                concentration,
                float(hz[z.argmax()]),
            )
        )
    a = np.asarray(observations)
    out = {}
    for ref in [1, 0]:
        rows = a[a[:, 0] == ref]
        status = dict(
            count=len(rows),
            median_correlation=float(np.median(rows[:, 1])),
            three_bands=int((rows[:, 2] >= 3).sum()),
            near_tone=int((rows[:, 3] >= 0.80).sum()),
            low_peak=int((rows[:, 4] < 150).sum()),
            median_peak_hz=float(np.median(rows[:, 4])),
            median_peak_share=float(np.median(rows[:, 3])),
        )
        out["retrieved" if ref else "other"] = status
    print(out, flush=True)
    save(out, RES / "support24.json")


if __name__ == "__main__":
    measure()
