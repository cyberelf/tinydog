"""Lock deployment choices before running the historical replays."""

import hashlib
import json

from package import package
from score90 import T, load

NAMES = {
    "accuracy": "ctx10p10f0wra",
    "compact": "ctx7p8f0wra",
    "voice": "ctx10p10f0dogr",
    "home": "ctx10p10f0whomer",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, row):
    for file, digest in row["sha256"].items():
        assert sha(T / file) == digest, (name, file)


def lock(names=NAMES, primary="accuracy"):
    assert primary in names
    dest = T / "frozen.json"
    if dest.exists():
        raise FileExistsError(dest)
    out = {}
    for k, name in names.items():
        package(name)
        for p in ["fresh", "test", "anonymous72"]:
            if (T / f"{name}_{p}_emb.npz").exists():
                raise ValueError("historical results exist")
        files = [
            name + s
            for s in (
                ".npz",
                ".json",
                "_io.json",
                "_choice.json",
                ".tflite",
                "/dog.tflite",
                "/params.hpp",
            )
        ]
        out[k] = dict(
            name=name, sha256={f: sha(T / f) for f in files}, **load(name + "_choice")
        )
    with dest.open("x") as f:
        json.dump(
            {"primary": primary, "threshold": "common", "goal": 0.90, "models": out},
            f,
            indent=2,
        )


if __name__ == "__main__":
    lock()
