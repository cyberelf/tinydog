"""Score the complete compiled C implementations. Keep annotations out of this step."""

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from checks import utc
from dsp import waves
from prepare6 import index, pcm
from runtime import library, stream
from windows import evaluate

PARTS = ("valid", "test", "fresh")


def verify_selection():
    meta = loadjson(ROOT / "selection.json")
    for p, h in meta["sha256"].items():
        assert digest(ROOT / p) == h
    for name, item in meta["programs"].items():
        for p, h in item["sha256"].items():
            assert digest(ROOT / "generated" / name / p) == h
    return meta


def main():
    file = R / "predictions.json"
    assert not file.exists()
    meta = verify_selection()
    models = meta["programs"]
    libs = {tag: library(ROOT / "generated" / tag, "score_" + tag) for tag in models}
    files = {}
    for key in PARTS:
        idx = index(key)
        r = idx["right"]
        x = pcm(key)
        bundle = {k: idx[k] for k in ("paths", "groups", "offsets")}
        for tag, m in models.items():
            assert libs[tag].state_bytes() == m["state"]
            z, decision = stream(libs[tag], x, idx)
            cfg = m["cfg"]
            ref = evaluate(waves(key, cfg.get("spec", False)), r, cfg)
            assert np.array_equal(z, ref), (key, tag, np.flatnonzero(z != ref)[:10])
            assert np.array_equal(decision, z >= m["threshold"])
            bundle[tag] = z
            print(key, tag, len(z), "scores identical", flush=True)
        p = R / (key + "_scores.npz")
        np.savez_compressed(p, **bundle)
        files[key] = {
            "sha256": digest(p),
            "windows": len(r),
            "files": int((idx["offsets"] == 0).sum()),
            "checked": len(r) * len(models),
        }
    dump(
        file,
        {
            "sealed_utc": utc(),
            "selection_sha256": digest(ROOT / "selection.json"),
            "parts": files,
        },
        True,
    )


if __name__ == "__main__":
    main()
