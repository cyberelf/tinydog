"""Collect development-only configurations, best epochs and INT8 calibration results."""

import json

from prepare import WORK as T


def collect():
    runs = {}
    for model in sorted(T.glob("*.npz")):
        name = model.stem
        cfg = model.with_suffix(".json")
        if not cfg.is_file():
            continue
        data = json.loads(cfg.read_text())
        if not isinstance(data, dict) or "trace" not in data:
            continue
        trace = data.pop("trace")
        info = {"epochs": len(trace), "best": max(trace, key=lambda r: r["score"])}
        calibration = T / (name + "_choice.json")
        if calibration.is_file():
            info["int8"] = dict(
                json.loads(calibration.read_text()),
                cache_bytes=data.pop("cache_bytes"),
                conv_macs=data.pop("conv_macs"),
                tflite=(T / (name + ".tflite")).stat().st_size,
            )
        if not name.startswith("ctx"):
            data.setdefault("room_weight", 1.0)
        info["config"] = data
        runs[name] = info
    return {"runs": runs}


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))
