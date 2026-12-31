"""Render one self-contained C99 implementation and measure its ESP32 sections."""

import os
import shutil
import subprocess
from pathlib import Path

from audio4 import ROOT

PREFIX = os.getenv("CROSS_COMPILE", "xtensa-esp-elf-")
FLAGS = [
    "-mdynconfig="
    + str(
        Path(shutil.which(PREFIX + "gcc") or "/bin/gcc").resolve().parents[1]
        / "lib/xtensa_esp32.so"
    ),
    "-std=c99",
    "-Oz",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-tree-loop-distribute-patterns",
    "-fstack-usage",
    "-ffunction-sections",
    "-fdata-sections",
    "-Wall",
    "-Wextra",
    "-Werror",
]
SRC = ROOT / "src"


def command(args, cwd):
    return subprocess.check_output(args, cwd=cwd, text=True)


def measure(folder):
    folder = Path(folder).resolve()
    command([PREFIX + "gcc", *FLAGS, "-c", "dog.c", "-o", "dog.o"], folder)
    undefined = command([PREFIX + "nm", "-u", "dog.o"], folder).strip()
    if undefined:
        raise ValueError("runtime dependencies: " + undefined)
    text = command([PREFIX + "size", "-A", "dog.o"], folder)
    info = {}
    for row in text.splitlines():
        if row.startswith(
            (".text", ".literal", ".rodata", ".data", ".bss", ".sdata", ".sbss")
        ):
            k, n, *_ = row.split()
            if int(n):
                info[k] = int(n)
    size = sum(info.values())
    raw = command([PREFIX + "size", "dog.o"], folder)
    assert size == int(raw.splitlines()[-1].split()[3]), (text, raw)
    stack = {}
    for row in (folder / "dog.su").read_text().splitlines():
        loc, n, kind = row.split("\t")
        assert kind == "static"
        stack[loc.split(":")[-1]] = int(n)
    return {
        "bytes": size,
        "sections": info,
        "stack": stack,
        "stack_upper": sum(stack.values()),
        "undefined": undefined,
    }
