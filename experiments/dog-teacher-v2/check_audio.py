"""Run end-to-end waveform inference on a stratified audit subset and compare with stored scores."""

from pathlib import Path

import numpy as np
from blind import signal, sources
from data import R, write
from inference import config, offline


def select(data, mode, cut, n):
    fp = np.unique(data["paths"])
    strength = np.array([np.max(data["v2_" + mode][data["paths"] == p]) for p in fp])
    ids = np.argsort(strength)
    return set(
        np.r_[
            fp[ids[np.rint(np.linspace(0, len(ids) - 1, n)).astype(int)]],
            fp[np.argsort(abs(strength - cut))[:3]],
        ]
    )


def main():
    cfg = config()
    reports = {}
    for split in ["test", "clips", "desed"]:
        mode = "single" if split == "clips" else "context"
        d = dict(np.load(R / (split + "_raw.npz")))
        cut = cfg[mode]["thresholds"]["recall90"]
        files = select(d, mode, cut, 20 if split == "desed" else 12)
        wavs = (
            ((p, signal(Path(p))) for p in sorted(files))
            if split == "test"
            else sources(split)
        )
        errors = []
        flips = 0
        seen = set()
        for p, a in wavs:
            if p not in files:
                continue
            seen.add(p)
            idx = d["paths"] == p
            z = d["v2_" + mode][idx]
            actual = np.asarray(list(offline(a, mode)))
            np.testing.assert_array_equal(actual[:, 0], d["offsets"][idx] / 16000)
            errors.extend(abs(z - actual[:, 1]))
            flips += int((actual[:, 2] != (z >= cut)).sum())
            if seen == files:
                break
        assert seen == files
        reports[split] = {
            "mode": mode,
            "files": sorted(files),
            "windows": len(errors),
            "max_abs_error": float(max(errors)),
            "mean_abs_error": float(np.mean(errors)),
            "decision_changes": flips,
        }
        print(
            split,
            "files",
            len(files),
            "windows",
            len(errors),
            "max diff",
            max(errors),
            "changed",
            flips,
            flush=True,
        )
    write("raw_audio_check.json", reports)


if __name__ == "__main__":
    main()
