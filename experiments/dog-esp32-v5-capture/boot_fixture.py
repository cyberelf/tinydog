"""Run one temporary PCM fixture image in Xtensa QEMU with separate serial outputs."""

import os
import subprocess
import sys
import time
from pathlib import Path


def main(base):
    raw = bytearray(b"\xff" * (1 << 21))
    for offset, name in [
        (0x1000, "bootloader/bootloader.bin"),
        (0x8000, "partition_table/partition-table.bin"),
        (0x10000, "tinydog90.bin"),
    ]:
        data = (base / name).read_bytes()
        assert offset + len(data) <= len(raw)
        raw[offset : offset + len(data)] = data
    image = base / "fixture.bin"
    log = base / "fixture-console.log"
    port = base / "fixture-wire.bin"
    image.write_bytes(raw)
    log.write_bytes(b"")
    port.write_bytes(b"")
    p = subprocess.Popen(
        [
            os.environ.get("QEMU", "qemu-system-xtensa"),
            "-machine",
            "esp32",
            "-nographic",
            "-no-reboot",
            "-monitor",
            "none",
            "-serial",
            f"file:{log}",
            "-serial",
            f"file:{port}",
            "-drive",
            f"file={image},if=mtd,format=raw",
        ],
        stdin=subprocess.DEVNULL,
    )
    end = time.monotonic() + 65
    try:
        while p.poll() is None and time.monotonic() < end:
            data = log.read_bytes()
            if any(
                mark in data
                for mark in (
                    b"fixture finished",
                    b"assert failed",
                    b"Guru Meditation",
                    b"Returned from app_main",
                    b"abort() was called",
                )
            ):
                break
            time.sleep(0.25)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    print(log.read_text(errors="replace")[-680:])
    print("Captured bytes", port.stat().st_size)
    assert b"fixture finished" in log.read_bytes() and port.stat().st_size > 32


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
