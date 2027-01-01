"""Post-lock sensitivity check, isolated from the three historical partitions."""

import json
import os
import subprocess
import sys
from pathlib import Path

from design4 import PARTS, SEED

HERE = Path(__file__).resolve().parent
T = Path(os.environ["T"])
EXPORT = HERE.parents[1] / "dog-esp32-v3/tools/export3.py"


def run():
    primary = json.loads((T / "frozen.json").read_text())["primary"]
    keys = list(dict.fromkeys(["control", primary]))
    out = {}
    for seed in (SEED + 1, SEED + 2):
        root = T / f"repeat{seed}"
        root.mkdir()
        for part in (*PARTS, "cal", "valid"):
            suffixes = [".npy", "_labels.npz"]
            if part in PARTS:
                suffixes.extend(["_hard.npy", "_teach.npy", "_v2.npz"])
            if primary == "overlay" and part in ("strong", "strong4000"):
                suffixes.append("_overlay.npy")
            for suffix in suffixes:
                fn = part + suffix
                (root / fn).symlink_to(T / fn)
        env = {**os.environ, "T": str(root)}
        subprocess.run(
            [sys.executable, HERE / "train4.py", *keys, "--seed", str(seed)],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run([os.environ["TF"], EXPORT, *keys], cwd=root, env=env, check=True)
        out[seed] = {}
        for name in keys:
            cfg = json.loads((root / f"{name}.json").read_text())
            choice = json.loads((root / f"{name}_choice.json").read_text())
            assert cfg["seed"] == seed and cfg["model_bytes"] == 57728
            out[seed][name] = {
                "epoch": max(cfg["trace"], key=lambda r: r["score"])["epoch"],
                "threshold": choice["common"],
                "metrics": {k: v["common"] for k, v in choice["metrics"].items()},
            }
        (T / "repeat.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
