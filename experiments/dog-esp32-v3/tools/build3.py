"""Build and boot every locked profile in an isolated ESP-IDF project copy."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

V = Path(__file__).resolve().parents[2] / "dog-esp32-v1"
T = Path(os.environ["T"]).resolve()
PROJECT = T / "esp"


def build():
    lock = json.loads((T / "frozen.json").read_text())
    for row in lock["models"].values():
        name = row["name"]
        for file in ("dog.tflite", "params.hpp"):
            src = T / name / file
            assert (
                hashlib.sha256(src.read_bytes()).hexdigest()
                == row["sha256"][name + "/" + file]
            )
            shutil.copyfile(src, PROJECT / "model" / file)
        print("Building", name, flush=True)
        subprocess.run(["idf.py", "build"], cwd=PROJECT, check=True)
        out = PROJECT / "build"
        subprocess.run(
            [sys.executable, V / "tools/boot.py", out], cwd=PROJECT, check=True
        )
        dest = T / name / "firmware"
        for file in (
            "bootloader/bootloader.bin",
            "partition_table/partition-table.bin",
            "tinydog90.bin",
            "flash_args",
            "boot.txt",
        ):
            (dest / file).parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(out / file, dest / file)
        with (dest / "size.txt").open("w") as f:
            subprocess.run(
                [sys.executable, "-m", "esp_idf_size", out / "tinydog90.map"],
                check=True,
                stdout=f,
            )


if __name__ == "__main__":
    build()
