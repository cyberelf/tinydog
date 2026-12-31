"""Fixed acoustic transforms. Neither annotations nor learned thresholds are accessed."""

import argparse
import time
from pathlib import Path

import numpy as np
import prep
import torch
from sound import Legacy, store_arrays
from specialist import Specialist


def run(dev):
    torch.set_num_threads(4)
    model = Legacy(dev)
    experts = {key: Specialist(key, dev) for key in ("atst", "passt", "beats")}
    for part in ("test", "fresh"):
        prep.MEMORY[part] = None
        if part == "test":
            prep.bark(part)
        else:
            prep.domestic(part)
        waves = prep.pcm(part)
        d = prep.metadata(part)
        f = Path("legacy_raw_" + part + ".npz")
        if not f.exists():
            features = {
                k: np.empty((len(waves), 250, 788), dtype="f2") for k in model.nets
            }
            rows = []
            for j in range(0, len(waves), 16):
                top = {}
                rows.append(model(waves[j : j + 16], d["lengths"][j : j + 16], top))
                for k, a in top.items():
                    features[k][j : j + len(a)] = a
                if j % 256 == 0:
                    print(part, "acoustic", j, time.strftime("%T"), flush=True)
            for k, x in features.items():
                np.save(f"general_{k}_{part}.npy", x)
            np.savez(f, **{k: np.concatenate([a[k] for a in rows]) for k in rows[0]})
            del features, rows
        for k, n in experts.items():
            store_arrays(n, k, part, 8 if k == "beats" else 16)
        store_arrays(model, "legacy", part, 16, "gain")
        del prep.MEMORY[part], waves


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    run(p.parse_args().device)
