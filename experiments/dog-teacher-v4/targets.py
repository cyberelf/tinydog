"""Read only training or validation references before sealing the held-out scores."""

from pathlib import Path

import numpy as np
from audio4 import dump
from prep import SR, R, anno, coverage, metadata, rows


def refs(part):
    if part not in ("valid", "train") and not (R / "predictions.json").is_file():
        raise ValueError("seal predictions first")
    data = metadata(part)
    paths = data["paths"][data["ix"][:, 0]]
    offsets = data["ix"][:, 2]
    lab = anno(part)
    ys = [coverage(lab[Path(p).name], t / SR) for p, t in zip(paths, offsets)]
    seconds = np.array([d for d, y in ys])
    frames = np.stack([y for d, y in ys])
    y = frames.max(1) > 0
    assert np.array_equal(y, seconds > 0)
    if part != "fresh":
        code = {"train": "5", "valid": "6", "test": "-1"}[part]
        manifest = [x for x in rows("windows.csv") if x["split"] == code]
        assert np.array_equal([x["path"] for x in manifest], paths)
        assert np.array_equal([int(x["offset"]) for x in manifest], offsets)
        assert np.array_equal([int(x["dog"]) for x in manifest], y)
    return y, seconds, frames


def audit():
    channel = {}
    videos = {}
    hashes = {}

    def unique(d, k, split):
        assert d.setdefault(k, split) == split, (k, d[k], split)

    for r in rows("sources.csv"):
        if not r["path"].endswith(".wav"):
            continue
        unique(channel, r["group"], r["split"])
        unique(videos, r["path"].split("+")[1], r["split"])
        unique(hashes, r["sha256"], r["split"])
    for r in rows("partitions.csv"):
        unique(videos, r["video"], r["split"])
        unique(hashes, r["sha256"], r["split"])
    import json

    for r in json.loads((R / "extra_sources.json").read_text()):
        unique(videos, r["path"][1:12], "extra")
        unique(hashes, r["sha256"], "extra")
    stats = {}
    for k in [
        "train",
        "valid",
        "test",
        "room",
        "cal",
        "fresh",
        "extra",
        "mix",
        "cats",
        "gain",
    ]:
        d = metadata(k)
        stats[k] = {
            "files": len(set(d["paths"])),
            "chunks": len(d["paths"]),
            "groups": len(set(d["group"])),
            "windows": len(d["ix"]),
        }
        if len(d["frames"]):
            stats[k].update(positives=int(d["frames"].max(1).sum()))
        if k in ("gain", "mix", "cats"):
            for p in d["source"]:
                for name in p.split("|"):
                    if name.startswith("strong_audios/"):
                        assert channel[name.split("/")[1].split("+")[0]] == "5"
                    elif (
                        name.startswith("Y")
                        and name.endswith(".wav")
                        and name[12:13] == "_"
                    ):
                        assert videos[name[1:12]] == "room"
                    else:
                        assert k == "cats"
    assert np.array_equal(refs("train")[2], metadata("train")["frames"])
    refs("valid")
    dump(R / "audit.json", stats)
    print("train sources disjoint from holdouts", stats["train"], stats["valid"])


if __name__ == "__main__":
    audit()
