"""Assemble a local macOS arm64 runner, four ESP32 bundles and anonymous reports."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from compare3 import paired
from firmware import assemble
from freeze90 import check
from pcm_check import verify
from resources import measure, sha
from score90 import T, load

V = Path(__file__).resolve().parents[2] / "dog-esp32-v1"
RESULTS = (
    "development.json",
    "frozen.json",
    "report.json",
    "groups.csv",
    "errors.json",
    "parity.json",
    "paired.json",
    "pcm.json",
    "resources.json",
)


def dump(path, contents):
    path.write_text(json.dumps(contents, indent=2) + "\n")


def bundle(dest, *, version="V3", comparison=paired, extra_results=()):
    models = load("frozen")["models"]
    for key, record in models.items():
        check(record["name"], record)
        measure(T / record["name"], record)
    dest.mkdir()
    for sub in ("profiles", "results", "scores", "models"):
        (dest / sub).mkdir()
    shutil.copy2(V / "detect.py", dest)
    native = {}
    costs = {}
    for key, record in models.items():
        name = record["name"]
        profile = dest / "profiles" / key
        shutil.copytree(T / name, profile)
        for ext in (".npz", ".json", "_io.json", "_choice.json"):
            shutil.copy2(T / (name + ext), dest / "models")
        for p in ("valid", "cal", "test", "fresh", "anonymous72"):
            shutil.copy2(T / f"{name}_scores_{p}.npy", dest / "scores")
        subprocess.run(
            [sys.executable, V / "tools/microbuild.py", profile], cwd=T, check=True
        )
        shutil.copy2(T / (key + "-pcm"), profile / "tinydog-macos-arm64")
        native[key] = {
            n: sha(profile / n) for n in ("dog.tflite", "tinydog-macos-arm64")
        }
        costs[key] = measure(profile, record)
    dump(dest / "native.json", native)
    dump(T / "resources.json", costs)
    dump(T / "paired.json", comparison(T))
    dump(T / "pcm.json", verify(dest))
    for name in (*RESULTS, *extra_results):
        shutil.copy2(T / name, dest / "results")
    assemble(dest, version)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path, help="New private bundle directory")
    bundle(ap.parse_args().dest.resolve())
