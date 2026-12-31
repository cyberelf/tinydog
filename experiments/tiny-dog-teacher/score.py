"""After the validation-only lock, score unchanged checkpoints on all windows."""

import hashlib
import json
import sys

import numpy as np
from data import ROOT, R, load, prepare, rows
from inference import Pipeline, components
from selection import run_alert


def main():
    lock = json.loads((ROOT / "lock.json").read_text())
    for f, h in lock["hashes"].items():
        assert hashlib.sha256((ROOT / "models" / f).read_bytes()).hexdigest() == h
    for s in sys.argv[1:]:
        if s == "test":
            prepare(s)
            x = load(s, "pcm")
            z = Pipeline(["conv720", "beats1", "beats2", "mirror"]).run(
                x, np.array([r["path"] for r in rows(s)])
            )
        elif s in ("train", "valid"):
            z = components(s)
        elif s == "alert":
            run_alert(Pipeline(lock["single"]["weights"]), "test", lock["single"])
            print("test alerts ready", flush=True)
            continue
        else:
            raise ValueError(s)
        t = load(s, "time")
        np.savez_compressed(
            R / ("windows_" + s + ".npz"),
            y=t.max(1),
            duration=t.sum(1).astype("int16"),
            **z,
        )
        print(s, "scored", flush=True)


if __name__ == "__main__":
    main()
