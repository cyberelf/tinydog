"""Offline integrity checks for the source-only archive. Requires Python 3.11+ and cc."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "experiments/dog-teacher-v6"
PORT = ROOT / "experiments/dog-heuristic-v2/esp32"
VARIANTS = ("tiny", "micro", "four", "eight")


def require(cond, why):
    if not cond:
        raise ValueError(why)


def main():
    for tree in ("tools", "pilots", "experiments"):
        for path in (ROOT / tree).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        for path in (ROOT / tree).rglob("*.json"):
            json.loads(path.read_text(encoding="utf-8"))
    frozen = json.loads((V6 / "results/frozen.json").read_bytes())
    for name, expected in {
        **frozen["code"],
        "selection.json": frozen["selection"],
    }.items():
        require(hashlib.sha256((V6 / name).read_bytes()).hexdigest() == expected, name)
    for f in ("metrics", "second_metrics"):
        record = json.loads((V6 / "results" / (f + ".json")).read_bytes())
        for part in ("test", "fresh"):
            r = record[part]
            for name, m in r["models"].items():
                tp, fp, fn, tn = (m[k] for k in ("tp", "fp", "fn", "tn"))
                require(
                    tp + fp + fn + tn == r["windows"] and tp + fn == r["positive"],
                    (name, part),
                )
                for key, val in [
                    ("precision", tp / (tp + fp)),
                    ("recall", tp / (tp + fn)),
                    ("f1", 2 * tp / (2 * tp + fp + fn)),
                ]:
                    require(
                        math.isclose(m[key], val, abs_tol=1e-10), (f, part, name, key)
                    )
    print("Sources, JSON, V6 code lock and confusion matrices OK")
    with tempfile.TemporaryDirectory() as d:
        for variant in VARIANTS:
            target = Path(d) / variant
            src = PORT / variant
            subprocess.run(
                [
                    os.getenv("CC", "cc"),
                    "-std=c11",
                    "-O2",
                    "-DDOG_TEST_MAIN",
                    "-I",
                    src,
                    src / "dog.c",
                    PORT / "portcheck.c",
                    "-o",
                    target,
                ],
                check=True,
            )
            subprocess.run([target], check=True)
            print("H2", variant, "OK")


if __name__ == "__main__":
    main()
