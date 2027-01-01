"""Repeat the four selected training runs or named development controls."""

import argparse
import json
from pathlib import Path

from ablations import run
from distill import train
from release import NAMES


def repeat(name, record):
    config = record["config"].copy()
    tap = config.pop("tap")
    if config.pop("future") != 0:
        raise ValueError("A streaming model must be causal")
    if name.startswith("ctx"):
        run(tap, config["past"], config["expert"], config["hard"], config["shift"])
    else:
        train(name, k=tap, epochs=record["epochs"], **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    runs = json.loads(
        (Path(__file__).resolve().parents[1] / "results/development.json").read_text()
    )["runs"]
    names = runs if args.all else (args.names or NAMES.values())
    for name in names:
        if name not in runs:
            parser.error(f"Unknown run {name}")
        repeat(name, runs[name])
