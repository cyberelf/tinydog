"""Development-only selection and locked historical replay for the five V5 profiles."""

import argparse
import json

from encode5 import T, extract
from export5 import calibrate
from freeze90 import check, sha
from grade90 import make, parts
from package import package
from score90 import load, params
from summary5 import SOURCES, choices


def screen():
    if (T / "frozen.json").exists():
        raise FileExistsError("already locked")
    runs = {}
    for src, recipes in SOURCES.items():
        for recipe in recipes.split():
            name = "ba_" + src + "_" + recipe
            cfg = load(name)
            assert cfg["source"] == src and cfg["name"] == recipe and not cfg["future"]
            size = load(name + "_io")["bytes"] + sum(
                x.nbytes for x in params(name).values()
            )
            task = (
                "joint" if cfg["room"] > 0 else ("voice" if cfg["room"] < 0 else "home")
            )
            row = calibrate(name, False)
            runs[name] = {
                "config": {k: v for k, v in cfg.items() if k != "trace"},
                "model_bytes": size,
                "task": task,
                "screen": {
                    "mean_ba": row["mean_ba"],
                    "cut": row["common"],
                    "metrics": {s: r["common"] for s, r in row["metrics"].items()},
                },
            }
    selected = choices(runs)
    (T / "development.json").write_text(
        json.dumps({"runs": runs, "selected": selected}, indent=2)
    )
    print(len(runs), selected, flush=True)


def freeze():
    dest = T / "frozen.json"
    dev = load("development")
    assert not dest.exists() and choices(dev["runs"]) == dev["selected"]
    models = {}
    for key, name in dev["selected"].items():
        for p in ("test", "fresh", "anonymous72"):
            if (T / f"{name}_{p}_emb.npz").exists():
                raise ValueError("already replayed")
        for p in ("valid", "cal"):
            extract(name, p, True)
        choice = calibrate(name, True)
        package(name)
        cfg = load(name)
        if cfg["width"] != 96 and "planes" not in cfg:
            header = T / name / "params.hpp"
            header.write_text(
                f"#define TINYDOG_READ_UNITS {cfg['width']}\n" + header.read_text()
            )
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
        models[key] = {
            "name": name,
            "sha256": {fn: sha(T / fn) for fn in files},
            **choice,
        }
    with dest.open("x") as f:
        json.dump(
            {
                "primary": "accuracy",
                "threshold": "common",
                "metric": "balanced_accuracy",
                "goal": 0.90,
                "models": models,
                "development_sha256": sha(T / "development.json"),
            },
            f,
            indent=2,
        )


def replay():
    frozen = load("frozen")
    assert sha(T / "development.json") == frozen["development_sha256"]
    for key, r in frozen["models"].items():
        check(r["name"], r)
        for p in parts(key):
            if p not in ("valid", "cal"):
                extract(r["name"], p, True)
    make({k: r["name"] for k, r in frozen["models"].items()})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("screen", "freeze", "replay"))
    {"screen": screen, "freeze": freeze, "replay": replay}[a.parse_args().stage]()
