"""Post-hoc ablation. Keep the classifier and labels frozen, change only segmentation."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def cut_peaks(x):
    # Frame centres 10, 20, ... ms. Smooth energy, then take square-root level in dBFS.
    duration = len(x) / 16000.0
    e = np.square(x[: len(x) // 160 * 160].astype("d")).reshape(-1, 160).mean(1)
    db = 10 * np.log10(gaussian_filter1d((e[1:] + e[:-1]) * 0.5, 1.7) + 1.0e-10)
    floor = float(np.percentile(db, 20))
    threshold = max(-65.0, floor + 8.0)
    peaks = (
        find_peaks(
            np.r_[db[0] - 9, db, db[-1] - 9],
            prominence=8.0,
            distance=18,
            height=threshold,
        )[0]
        - 1
    )
    segments = []
    for j, p in enumerate(peaks):
        # valley between successive maxima or the first sufficiently deep drop.
        l = 0 if not j else peaks[j - 1] + db[peaks[j - 1] : p + 1].argmin()
        r = (
            len(db) - 1
            if j == len(peaks) - 1
            else p + db[p : peaks[j + 1] + 1].argmin()
        )
        level = max(floor + 3, db[p] - 15)
        a = b = int(p)
        while a > l and db[a] > level:
            a -= 1
        while b < r and db[b] > level:
            b += 1
        t = (int(p) + 1) / 100.0
        segments.append(
            (max(0.0, (a + 1) / 100.0 - 0.04), min(duration, (b + 1) / 100.0 + 0.08), t)
        )
    return db, threshold, segments
