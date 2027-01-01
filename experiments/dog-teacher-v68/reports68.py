"""Compare the portable implementation with the original fold result tables."""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(i, name):
    base = HERE.parent / f"dog-teacher-v{i}"
    if not base.is_dir():
        base = HERE.parent / f"v{i}"
    return json.loads((base / "results" / (name + ".json")).read_text())


def check(branch):
    home = branch == "home"
    if home:
        expected = report(52, "home52")["results"]["anchor_tracks_contrast"]["total"]
    else:
        expected = report(51, "voice51")["results"]["language_time"]
    data = report(68, branch + "_folds68")
    assert data["oof"] == expected
    assert data["folds"] == (5 if home else 15)
    assert 0.0 <= data["maximum"] < 1.0e-5
    weights = report(68, branch + "_rule68")
    assert len(weights["heads"]) == (1 if home else 2)
    for d in weights["heads"]:
        assert len(d["mu"]) == len(d["sd"]) == len(d["update"]) > 0
        assert min(d["sd"]) > 0
        assert all(
            math.isfinite(z)
            for z in [
                d["cut"],
                *weights["file"],
                *d["mu"],
                *d["sd"],
                *d["update"],
                *d["local"],
            ]
        )
    for i in (67, 68):
        replay = report(i, f"{branch}_replay{i}")
        assert replay["rows" if i == 67 else "windows"] == (11168 if home else 1903)
        assert replay["flips"] == 0 and 0 <= replay["maximum"] < 0.001
        raw = report(i, f"{branch}_single{i}")
        assert (
            raw["windows"] > 0
            and raw["flips"] == 0
            and 0 <= raw["mean"] <= raw["maximum"] < 0.001
        )
    print(branch, *(expected[k] for k in ("tp", "fp", "fn")))


if __name__ == "__main__":
    check("home")
    check("voice")
