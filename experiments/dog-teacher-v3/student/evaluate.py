"""Evaluate fixed, one-second INT8 models against the teacher experiment's same recording windows."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from audio_data import transform
from int8 import run
from learn import ROOT, reduce

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import R, read
from metrics import report


def main():
    prefix = "levels_" if "--levels" in sys.argv else ""
    cfg = json.loads((ROOT / ("levels.json" if prefix else "index.json")).read_text())
    models = cfg["models"]
    out = {}
    for key in ["test", "desed", "fresh", "clips"]:
        s = np.load(R / (key + "_scores.npz"))
        x = np.load(key + "_edge.npy")
        assert len(s["paths"]) == len(x)
        results = {}
        for name, model in models.items():
            buf = (ROOT / "models" / (name + ".tflite")).read_bytes()
            assert hashlib.sha256(buf).hexdigest() == model["sha256"]
            z, meta = run(buf, transform(x, model["mode"]))
            assert meta["ops"] == model["ops"]
            results[name] = reduce(z)
        np.savez_compressed(
            ROOT / "results" / (prefix + key + "_scores.npz"), **results
        )
        for part in ["clips_test", "clips_validation"] if key == "clips" else [key]:
            table = read(part + "_windows.csv")
            if key == "clips":
                mapping = {p: i for i, p in enumerate(s["paths"])}
                idx = np.array([mapping[r["file"]] for r in table])
            else:
                idx = np.arange(len(table))
            assert list(s["paths"][idx]) == [r["file"] for r in table]
            assert list(s["offsets"][idx]) == [int(r["offset"]) for r in table]
            y = np.array([int(r["dog"]) for r in table])
            out[part] = {}
            for name, z in results.items():
                cut = models[name]["threshold"]
                m = report(z[idx], y, cut)
                if "speech" in table[0]:
                    speech = np.array([r["speech"] == "1" for r in table]) & (y == 1)
                    cats = np.array([r["cat"] == "1" for r in table]) & (y == 0)
                    m.update(
                        speech_tp=int((z[idx][speech] >= cut).sum()),
                        cat_fp=int((z[idx][cats] >= cut).sum()),
                    )
                out[part][name] = m
                print(
                    part,
                    name,
                    "P {:.4f} R {:.4f} F1 {:.4f}".format(
                        m["precision"], m["recall"], m["f1"]
                    ),
                    flush=True,
                )
    (ROOT / "results" / (prefix + "metrics.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
