"""Compare two families on development only, freeze once and replay the winners."""

import argparse
import json

from freeze90 import lock
from grade90 import make
from layout3 import BUDGETS, DEEP, WIDTHS, readout_bytes
from score90 import T, load


def candidate(name, budget, widths):
    cfg = load(name)
    trace = cfg.pop("trace")
    assert len(trace) == cfg["epochs"] and cfg["budget"] == budget
    assert tuple(cfg["widths"]) == widths and cfg["future"] == 0
    n = (T / (name + ".tflite")).stat().st_size
    assert cfg["model_bytes"] == n + readout_bytes(*widths[-2:], cfg["past"])
    quant = load(name + "_choice")
    mean = sum(quant["metrics"][p]["common"]["f1"] for p in ("valid", "cal")) / 2
    return {
        "config": cfg,
        "tflite": n,
        "best": max(trace, key=lambda v: v["score"]),
        "int8": quant,
        "mean_f1": mean,
    }


def freeze():
    dest = T / "development.json"
    if dest.exists() or (T / "frozen.json").exists():
        raise FileExistsError("Use a clean directory for a new evaluation")
    runs = {}
    models = {}

    def ranking(name):
        r = runs[name]
        return (r["mean_f1"], -r["config"]["model_bytes"])

    for b in BUDGETS:
        eligible = []
        for tag, options in (("stream", WIDTHS), ("deep", DEEP)):
            name = f"{tag}{b}"
            for part in ("test", "fresh", "anonymous72"):
                if (T / f"{name}_{part}_emb.npz").exists():
                    raise ValueError(f"Historical replay exists for {name}")
            r = runs[name] = candidate(name, b, options[b])
            if r["config"]["model_bytes"] <= 1024 * b:
                eligible.append(name)
        models[f"k{b}"] = max(eligible, key=ranking)
    primary = max(models, key=lambda key: ranking(models[key]))
    lock(models, primary)
    with dest.open("x") as f:
        json.dump({"models": models, "primary": primary, "runs": runs}, f, indent=2)
    print(primary, models)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["freeze", "grade"])
    if ap.parse_args().action == "freeze":
        freeze()
    else:
        make(load("development")["models"])
