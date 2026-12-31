"""Waveform replay of all operating modes, including the second-pass decision rule."""

import sys

import numpy as np
import torch
from audio4 import HOP, R, dump, signal
from context import settings
from evaluate import verify
from inference import Detector
from prep import home


def run(device):
    cfg = verify()
    torch.set_num_threads(4)
    cuts = {k: cfg[k]["threshold"] for k in ["general", "expanded"]}
    cuts.update({k: settings()[k]["cut"] for k in ["tuned", "temporal"]})
    net = Detector(device)
    out = {}
    for part in ("test", "fresh"):
        first = dict(np.load(R / f"{part}_scores.npz"))
        second = dict(np.load(R / f"{part}_second.npz"))
        ids = first["paths"]
        files = list(dict.fromkeys(ids))
        wanted = set(files[:7] + [max(files, key=lambda path: (ids == path).sum())])
        waves = {}
        if part == "fresh":
            for name, w in home(part):
                if name in wanted:
                    waves[name] = w
                if len(waves) == len(wanted):
                    break
        else:
            waves = {name: signal(name) for name in sorted(wanted)}
        assert set(waves) == wanted
        details = []
        changed = {k: 0 for k in cuts}
        gap = {k: 0 for k in cuts}
        n = 0
        for name, w in waves.items():
            actual = net.scores(w, with_context=True)
            take = ids == name
            n += int(take.sum())
            np.testing.assert_array_equal(
                first["offsets"][take], np.arange(take.sum()) * HOP
            )
            for k, t in cuts.items():
                ref = (first if k in first else second)[k][take]
                gap[k] = max(gap[k], float(abs(ref - actual[k]).max()))
                for slot in np.flatnonzero((ref >= t) != (actual[k] >= t)):
                    details.append(
                        {
                            "path": str(name),
                            "start_s": float(slot * 0.5),
                            "mode": k,
                            "archived": float(ref[slot]),
                            "recomputed": float(actual[k][slot]),
                            "cut": t,
                        }
                    )
                changed[k] += int(((ref >= t) != (actual[k] >= t)).sum())
        out[part] = {
            "files": len(waves),
            "windows": n,
            "decision_changes": changed,
            "max_abs": gap,
            "differences": details,
        }
        print(part, out[part], flush=True)
    dump(
        R / ("recheck.json" if device == "cpu" else "recheck_" + device + ".json"), out
    )


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "cpu")
