"""Run the deployment C on continuous PCM. No evaluation annotations are loaded here."""

import time

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from dsp import extract, frames
from freeze import library, stream
from pico import paired, rate
from prepare6 import index, pcm
from select6 import compute, decisions, spec_of, utc

PARTS = ("valid", "test", "fresh")


def verify_selection():
    path = ROOT / "selection.json"
    meta = loadjson(path)
    for name, h in meta["sha256"].items():
        assert digest(ROOT / name) == h
    for tag, o in meta["programs"].items():
        for name, h in o["sha256"].items():
            assert digest(ROOT / "generated" / tag / name) == h
    return meta


def reference(tag, row, r, features, bank):
    if tag in ("peak", "pico"):
        z = rate(paired(features[2], r), bank[tag + "_gene"])
        return z // 50 if tag == "peak" else z
    spec = spec_of(row["bank"])
    fr = bank[tag + "_frame"] if row["frames"] else None
    x = compute(features[spec], r, spec, fr, row["frame_depth"])
    return decisions(x, bank[tag + "_window"], row["depth"], row["bank"])


def main():
    out = R / "predictions.json"
    assert not out.exists()
    meta = verify_selection()
    bank = np.load(R / "programs.npz")
    models = meta["programs"]
    libs = {k: library(ROOT / "generated" / k, "run_" + k) for k in models}
    files = {}
    for part in PARTS:
        idx = index(part)
        r = idx["right"]
        x = pcm(part)
        for spec in (0, 1, 2):
            extract(part, spec)
        features = {k: frames(part, k) for k in (0, 1, 2)}
        bundle = {k: idx[k] for k in ("paths", "offsets", "groups")}
        for k, row in models.items():
            assert libs[k].state_bytes() == row["state_bytes"]
            before = time.perf_counter()
            scores, binary = stream(libs[k], x, idx)
            seconds = time.perf_counter() - before
            ref = reference(k, row, r, features, bank)
            assert np.array_equal(ref, scores), (
                part,
                k,
                np.flatnonzero(ref != scores)[:5],
            )
            assert np.array_equal(scores >= row["threshold"], binary)
            bundle[k] = scores
            print(part, k, len(scores), "equal", round(seconds, 3), "s", flush=True)
        path = R / (part + "_scores.npz")
        np.savez_compressed(path, **bundle)
        files[part] = {
            "sha256": digest(path),
            "windows": len(r),
            "files": int((idx["offsets"] == 0).sum()),
            "checked": len(r) * len(models),
        }
    dump(
        out,
        {
            "sealed_utc": utc(),
            "selection_sha256": digest(ROOT / "selection.json"),
            "parts": files,
        },
        True,
    )


if __name__ == "__main__":
    main()
