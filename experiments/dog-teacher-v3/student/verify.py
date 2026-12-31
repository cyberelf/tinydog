"""Check the delivered INT8 models and recompute decisions using archived scores."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from data import R, read
from metrics import report


def main():
    count = 0
    checked = set()
    for prefix, meta in (("", "index.json"), ("levels_", "levels.json")):
        cfg = json.loads((BASE / meta).read_text())
        models = cfg["models"]
        root = BASE / "results"
        summary = json.loads((root / (prefix + "metrics.json")).read_text())
        assert set(summary) == {
            "fresh",
            "desed",
            "test",
            "clips_test",
            "clips_validation",
        }
        assert cfg["selected"] in models
        for name, model in models.items():
            buf = (BASE / "models" / (name + ".tflite")).read_bytes()
            assert len(buf) == model["bytes"]
            assert hashlib.sha256(buf).hexdigest() == model["sha256"]
        for part, result in summary.items():
            table = read(part + "_windows.csv")
            key = "clips" if part.startswith("clips") else part
            with np.load(R / (key + "_scores.npz")) as a:
                names, offsets = a["paths"], a["offsets"]
            if key == "clips":
                ids = {p: j for j, p in enumerate(names)}
                idx = np.array([ids[r["file"]] for r in table])
            else:
                idx = np.arange(len(names))
            assert list(names[idx]) == [r["file"] for r in table]
            assert list(offsets[idx]) == [int(r["offset"]) for r in table]
            y = np.array([int(r["dog"]) for r in table])
            with np.load(root / (prefix + key + "_scores.npz")) as pred:
                assert set(pred.files) == set(models) == set(result)
                for name, model in models.items():
                    v = pred[name][idx]
                    threshold = model["threshold"]
                    m = report(v, y, threshold)
                    if "speech" in table[0]:
                        overlap = np.array([r["speech"] == "1" for r in table]) & (
                            y == 1
                        )
                        cats = np.array([r["cat"] == "1" for r in table]) & (y == 0)
                        m.update(
                            speech_tp=int((v[overlap] >= threshold).sum()),
                            cat_fp=int((v[cats] >= threshold).sum()),
                        )
                    assert m == result[name], (part, name)
                    if (name, part) not in checked:
                        checked.add((name, part))
                        count += len(y)
    check = json.loads((BASE / "results/cpp_check.json").read_text())
    assert check["model"] == cfg["selected"] and check["logit_mismatch"] == 0
    assert all(check[k]["flips"] == 0 for k in ("windows", "stream"))
    print("INT8 decisions verified:", count)


if __name__ == "__main__":
    main()
