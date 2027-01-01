"""Verify the V12 control against historical V72 window labels with the standard library."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(
        next(
            x
            for x in [ROOT.parent / "v78", ROOT.parent / "dog-teacher-v78"]
            if x.is_dir()
        )
    ),
)
from check78 import confusion, folder, numbers, prior, recount


def check():
    prior()
    recount(84)
    res = ROOT / "results"
    rows = json.loads((folder(72) / "results/anonymous72.json").read_text())
    z = json.loads((res / "old84.json").read_text())
    if any(len(r["truth"]) != len(h) for r, h in zip(rows, z, strict=True)):
        raise ValueError("dimension")
    full = json.loads((res / "all84.json").read_text())
    y = "".join(r["truth"] for r in rows)
    for name, key in [("old", "old"), ("a", "home67"), ("b", "home68")]:
        pred = "".join(z) if name == "old" else "".join(r[key] for r in rows)
        if numbers(*confusion(pred, y)) != full[name]:
            raise ValueError("metrics")
    strict = [h for h, r in zip(z, rows, strict=True) if r["keep"]]
    stored = json.loads((res / "decisions84.json").read_text())
    if strict != [r["old"] for r in stored]:
        raise ValueError("strict")
    print(full["old"])


if __name__ == "__main__":
    check()
