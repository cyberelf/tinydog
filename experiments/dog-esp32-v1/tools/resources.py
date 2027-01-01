"""Size, integrity and QEMU evidence from the four frozen ESP-IDF builds."""

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = (
    "bootloader/bootloader.bin",
    "partition_table/partition-table.bin",
    "tinydog90.bin",
    "flash_args",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(folder, rec):
    name = rec["name"]
    model = folder / "dog.tflite"
    assert sha(model) == rec["sha256"][name + "/dog.tflite"]
    assert sha(folder / "params.hpp") == rec["sha256"][name + "/params.hpp"]
    header = (folder / "params.hpp").read_text()
    past = int(re.search(r"kHistory = (\d+);", header)[1])
    width = int(re.search(r"kChannels = (\d+),", header)[1])
    m = re.search(r"#define TINYDOG_READ_UNITS (\d+)", header)
    units = int(m[1]) if m else 96
    head = units * (6 + past) * width + 7 * units + 2 * 4 * (units + 7)
    fw = folder / "firmware"
    app = (fw / "tinydog90.bin").read_bytes()
    assert app.count(model.read_bytes()) == 1
    log = (fw / "boot.txt").read_text()
    assert "SELFTEST OK" in log and "ready free=" in log and "FAILED" not in log
    checks = re.findall(r"check=(\d) score=([-\d.]+) expected=([-\d.]+)", log)
    assert [s[0] for s in checks] == ["1", "2", "3"] and all(
        s[1] == s[2] for s in checks
    )
    info = {
        k: int(v) for k, v in re.findall(r"(arena|reserved|front|history)=(\d+)", log)
    }
    assert len(info) == 4
    static = (fw / "size.txt").read_text()
    return {
        "tflite": model.stat().st_size,
        "head": head,
        "model": head + model.stat().st_size,
        "app": len(app),
        "bootloader": (fw / FILES[0]).stat().st_size,
        "static_dram": int(re.search(r"Used static DRAM:\s*(\d+)", static)[1]),
        "static_iram": int(re.search(r"Used static IRAM:\s*(\d+)", static)[1]),
        "qemu": dict(info, checks=[float(s[1]) for s in checks], i2s_ready=True),
        "sha256": {file: sha(fw / file) for file in FILES},
    }


if __name__ == "__main__":
    lock = json.loads((ROOT / "results/frozen.json").read_text())
    profiles = Path(sys.argv[1])
    print(
        json.dumps(
            {k: measure(profiles / k, row) for k, row in lock["models"].items()},
            indent=2,
        )
    )
