"""Create an unlabeled, locked prediction table for each source before grading any of them."""

import datetime

import numpy as np
from data import ROOT, R, load, rows, write
from inference import cached, combine, config, digest, get_net, raw

SETS = ["valid", "test", "clips", "desed"]


def predict(split, cfg):
    modes = ["single"] if split == "clips" else ["context", "single"]
    keys = set()
    for m in modes:
        keys.update(cfg[m]["weights"])
        keys.update(cfg["reference"][m]["weights"])
    nets = {k: get_net(k) for k in sorted(keys)}
    pcm, paths, features = cached(split)
    if split in ("clips", "desed"):
        offsets = load(split, "offset")
    else:
        offsets = np.array([int(r["offset"]) for r in rows(split)])
    assert np.all((paths[1:] != paths[:-1]) | (np.diff(offsets) == 8000))
    scores = raw(nets, pcm, paths, features)
    data = {"paths": paths, "offsets": offsets}
    for m in modes:
        data["v1_" + m] = combine(cfg["reference"][m]["weights"], scores)
        data["v2_" + m] = combine(cfg[m]["weights"], scores)
    file = R / (split + "_raw.npz")
    with file.open("xb") as f:
        np.savez_compressed(f, **data)
    print("Saved", split, len(pcm), flush=True)
    return digest(file)


def main():
    cfg = config()
    info = {"lock_sha256": digest(ROOT / "lock.json"), "sets": {}}
    for name in SETS:
        info["sets"][name] = predict(name, cfg)
    info["created_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    write("prediction_manifest.json", info)


if __name__ == "__main__":
    main()
