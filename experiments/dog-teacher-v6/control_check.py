"""Independent control alignment check. No output feeds back into detection."""

import csv
import io
import tarfile
from collections import defaultdict

import numpy as np
from audio4 import R, dump
from metrics import curve
from prep import home
from synthetic import chosen


def run():
    data = np.load(R / "control_evidence.npz")
    z = np.load(R / "control_second.npz")
    np.testing.assert_array_equal(z["paths"], data["paths"])
    names = data["paths"][::19]
    selected = set(chosen())
    actual = [name for name, w in home("synth") if name in selected]
    np.testing.assert_array_equal(np.repeat(actual, 19), z["paths"])
    assert len(set(names)) == 768 and set(names) == selected
    lab = defaultdict(list)
    with tarfile.open("meta.tar.gz") as f:
        p = next(
            n
            for n in f.getnames()
            if n.endswith("synthetic21_validation/soundscapes.tsv")
        )
        for d in csv.DictReader(
            io.StringIO(f.extractfile(p).read().decode("utf-8-sig")), delimiter="\t"
        ):
            lab[d["filename"], d["event_label"]].append(
                (float(d["onset"]), float(d["offset"]))
            )
    stats = {}
    starts = np.arange(19) / 2
    for tag, k in [("Dog", "dog"), ("Speech", "voice"), ("Cat", "cat")]:
        y = np.zeros((len(names), 19), bool)
        for i, n in enumerate(names):
            for left, right in lab[n, tag]:
                y[i] |= (starts < right) & (starts + 1 > left)
        s = np.mean(
            [
                data["spec_" + model + k + "Peak"]
                for model in ("atst", "passt", "beats")
            ],
            axis=0,
        ).reshape(-1, 19)
        if k == "dog":
            np.testing.assert_array_equal(y.ravel(), np.load(R / "control_y.npy"))
            pred = z["temporal"].reshape(-1, 19) >= -0.06
            detected = np.any(pred & y, axis=1)
            stats.update(
                dog_files=int(y.any(1).sum()),
                detected_files=int(detected.sum()),
                missed_positive_windows_in_undetected_files=int(y[~detected].sum()),
            )
        # Equal support for every lag, compare aligned scores to shifted scores within the same file.
        lag_ap = {}
        for lag in range(-4, 5):
            _, p, r, _ = curve(s[:, 4 + lag : 15 + lag].ravel(), y[:, 4:15].ravel())
            lag_ap[str(lag / 2)] = float(p @ np.diff(np.r_[0, r]))
        stats[tag] = {
            "ap_by_shift": lag_ap,
            "highest_shift": max(lag_ap, key=lag_ap.get),
        }
    dump(R / "control_check.json", stats)
    print(stats)


if __name__ == "__main__":
    run()
