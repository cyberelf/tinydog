"""Freeze all equal-budget controls and name the primary by development F1 only."""

import argparse
import hashlib
import json

from design4 import PARTS, RECIPES
from freeze90 import lock
from grade90 import make
from layout3 import DEEP
from release3 import candidate
from score90 import T, load
from targets4 import weights


def freeze():
    dest = T / "development.json"
    if dest.exists() or (T / "frozen.json").exists():
        raise FileExistsError("Freeze once per workspace")
    runs = {}
    for name, (kd, mult, soft) in RECIPES.items():
        r = runs[name] = candidate(name, 64, DEEP[64])
        cfg = r["config"]
        assert (cfg["feature"], cfg["multiplier"], cfg["soft"]) == (kd, mult, soft)
        assert cfg["model_bytes"] == 57728 and cfg["conv_macs"] == 1532928
    models = {name: name for name in runs}
    primary = max(models, key=lambda k: runs[k]["mean_f1"])
    hashes = {
        k: hashlib.sha256(weights(v, k).read_bytes()).hexdigest()
        for v, k in [(2, "compact"), (3, "k64")]
    }
    assert set(load("mining")) == set(PARTS)
    lock(models, primary)
    with dest.open("x") as f:
        json.dump(
            {"models": models, "primary": primary, "weights": hashes, "runs": runs},
            f,
            indent=2,
        )
    print(primary, "locked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "grade"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        make(load("development")["models"])
