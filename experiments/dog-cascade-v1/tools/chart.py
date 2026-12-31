"""Build a self-contained offline comparison from measured counts."""

import json

from audio4 import ROOT, R, loadjson
from support import FRONT, MODES


def make():
    data = {}
    source = loadjson(R / "metrics.json")
    for k in ("fresh", "test", "valid", "cal"):
        part = source[k]
        net = {}
        for model in MODES:
            net[model] = {}
            for name, z in part["networks"][model].items():
                if name != "base" and name.split("_")[0] not in FRONT:
                    continue
                net[model][name] = {
                    field: z[field]
                    for field in (
                        "tp",
                        "fp",
                        "fn",
                        "removed_fp",
                        "lost_tp",
                        "calls",
                        "precision",
                        "recall",
                        "f1",
                        "skip",
                    )
                }
                net[model][name]["interval"] = z["vs_base_ci95"]["f1"]
        data[k] = {
            "n": part["windows"],
            "a": part["positive"],
            "net": net,
            "g": {
                f: {
                    r: {p: v[p] for p in ("cut", "tp", "recall", "fn")}
                    for r, v in part["gates"][f].items()
                }
                for f in FRONT
            },
        }
    out = (
        (ROOT / "src/chart.html")
        .read_text()
        .replace("__DATA__", json.dumps(data, separators=(",", ":")))
    )
    (R / "comparison.html").write_text(out)


if __name__ == "__main__":
    make()
