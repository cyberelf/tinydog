"""Compare portable CPU inference on fixed recordings against the sealed score archive."""

import numpy as np
import torch
from audio4 import ROOT, R, digest, dump, loadjson, signal
from choose4 import combine
from inference import Detector
from prep import metadata, pcm


def samples(part):
    data = metadata(part)
    paths = data["paths"][data["ix"][:, 0]]
    names, counts = np.unique(paths, return_counts=True)
    subset = np.unique(
        np.r_[np.linspace(0, len(names) - 1, 6, dtype=int), counts.argmax()]
    )
    with np.load(R / (part + "_scores.npz")) as d:
        archive = dict(d)
    for name in names[subset]:
        if part == "fresh":
            (i,) = np.flatnonzero(data["paths"] == name)
            wave = np.array(pcm(part)[i, : data["lengths"][i]])
        else:
            wave = signal(name)
        yield str(name), wave, paths == name, archive


def main():
    torch.set_num_threads(4)
    sealed = loadjson(R / "predictions.json")
    results = {}
    for mode in ["fusion", "standard"]:
        model = Detector(mode, "cpu")
        stats = []
        for part in ["valid", "test", "fresh"]:
            assert digest(R / (part + "_scores.npz")) == sealed["scores"][part]
            for name, w, sel, archive in samples(part):
                ref = combine(model.config, archive)[sel]
                z = model.scores(w)
                assert z.shape == ref.shape
                delta = np.abs(z - ref)
                stats.append(
                    {
                        "part": part,
                        "path": name,
                        "windows": len(z),
                        "max_abs": float(delta.max()),
                        "mae": float(delta.mean()),
                        "flips": int(
                            np.sum((z >= model.threshold) != (ref >= model.threshold))
                        ),
                    }
                )
            print(mode, part, stats[-1], flush=True)
        assert len(list(model.detect(np.zeros(1533, dtype="f")))) == 1
        for bad in ([], [np.nan], [[1.0]]):
            try:
                model.scores(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid audio accepted")
        results[mode] = {
            "recordings": len(stats),
            "windows": sum(s["windows"] for s in stats),
            "max_abs": max(s["max_abs"] for s in stats),
            "flips": sum(s["flips"] for s in stats),
            "files": stats,
        }
        print(
            mode, {k: v for k, v in results[mode].items() if k != "files"}, flush=True
        )
        del model
    dump(
        R / "inference_check.json",
        {
            "device": "cpu",
            "torch": str(torch.__version__),
            "selection_sha256": digest(ROOT / "selection.json"),
            "models": results,
        },
    )


if __name__ == "__main__":
    main()
