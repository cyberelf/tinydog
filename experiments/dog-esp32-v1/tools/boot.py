"""Exercise the real ESP-IDF image on Espressif Xtensa QEMU. No board flashing."""

import os
import subprocess
import sys
import time
from pathlib import Path

base = Path(sys.argv[1]).resolve()
exe = os.environ.get("QEMU", "qemu-system-xtensa")
raw = bytearray([255]) * (2**21)
for off, f in [
    (0x1000, "bootloader/bootloader.bin"),
    (0x8000, "partition_table/partition-table.bin"),
    (0x10000, "tinydog90.bin"),
]:
    a = (base / f).read_bytes()
    assert off + len(a) <= len(raw)
    raw[off : off + len(a)] = a
dest = base / "flash-qemu.bin"
dest.write_bytes(raw)
log = base / "boot.txt"
with log.open("wb") as f:
    p = subprocess.Popen(
        [
            exe,
            "-machine",
            "esp32",
            "-nographic",
            "-no-reboot",
            "-drive",
            f"file={dest},if=mtd,format=raw",
        ],
        stdout=f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 125
    try:
        while time.monotonic() < deadline:
            data = log.read_bytes()
            if (
                any(
                    z in data
                    for z in [
                        b"SELFTEST FAILED",
                        b"ready free=",
                        b"Guru Meditation",
                        b"abort() was called",
                        b"assert failed:",
                    ]
                )
                or p.poll() is not None
            ):
                break
            time.sleep(0.4)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(6)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
text = log.read_text(errors="replace")
print("\n".join(text.splitlines()[-12:]))
if "SELFTEST OK" not in text or "ready free=" not in text:
    raise SystemExit(1)
