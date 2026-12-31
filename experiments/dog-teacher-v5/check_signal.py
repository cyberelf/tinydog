"""Compare CPU raw audio inference with the sealed validation and retest scores."""

import time

import numpy as np
import torch
from audio4 import ROOT, SR, R, digest, dump, loadjson, signal
from choose5 import combine
from inference import Detector
from prep import pcm


def records(part):
    with np.load(R / (part + "_truth.npz")) as t:
        paths = t["paths"]
    names, indices, counts = np.unique(paths, return_index=True, return_counts=True)
    selected = np.unique(
        np.r_[np.linspace(0, len(names) - 1, 6, dtype=int), counts.argmax()]
    )
    if part == "fresh":
        data = pcm(part)
        order = np.argsort(np.argsort(indices))
        assert len(names) == len(data)
        with np.load("fresh.npz") as meta:
            assert np.array_equal(meta["paths"][order], names)
            lengths = meta["lengths"]
    for name in names[selected]:
        if part != "fresh":
            w = signal(name)
        else:
            (idx,) = np.flatnonzero(names == name)
            index = order[idx]
            w = np.array(data[index, : lengths[index]])
        yield str(name), w, paths == name


def main():
    torch.set_num_threads(4)
    sealed = loadjson(R / "predictions.json")
    model = Detector()
    stats = []
    for part in ("valid", "test", "fresh"):
        path = R / (part + "_scores.npz")
        assert digest(path) == sealed["scores"][part]
        with np.load(path) as saved:
            ref = combine(model.config, dict(saved))
        for name, w, ids in records(part):
            start = time.perf_counter()
            active = list(model.detect(w))
            dt = time.perf_counter() - start
            ts, z, yes = map(np.asarray, zip(*active))
            expect = ref[ids]
            assert np.array_equal(ts, np.arange(len(expect)) * 0.5)
            delta = np.abs(z - expect)
            assert np.isfinite(z).all() and delta.max() < 0.05
            stats.append(
                {
                    "part": part,
                    "file": name,
                    "windows": len(z),
                    "max_abs": float(delta.max()),
                    "mean_abs": float(delta.mean()),
                    "flips": int((yes != (expect >= model.threshold)).sum()),
                    "audio_s": len(w) / SR,
                    "cpu_wall_s": dt,
                }
            )
        print(part, len(stats), flush=True)
    assert len(list(model.detect(np.zeros(137, dtype="f")))) == 1
    for w in ([], [[0.5]], [np.nan], [np.inf]):
        try:
            model.scores(w)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    info = {
        "selection": digest(ROOT / "selection.json"),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "recordings": len(stats),
        "windows": sum(v["windows"] for v in stats),
        "max_abs": max(v["max_abs"] for v in stats),
        "flips": sum(v["flips"] for v in stats),
        "audio_s": sum(v["audio_s"] for v in stats),
        "cpu_wall_s": sum(v["cpu_wall_s"] for v in stats),
    }
    print(info, flush=True)
    dump(R / "inference_check.json", {**info, "details": stats})


if __name__ == "__main__":
    main()
