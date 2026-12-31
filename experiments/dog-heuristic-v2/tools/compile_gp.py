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


def build_host(src, output):
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-std=c99",
            "-O3",
            "-ffreestanding",
            "-fno-builtin",
            "-fPIC",
            "-shared",
            "-I" + str(src),
            str(Path(src) / "dog.c"),
            str(ROOT / "tools" / "verify_feed.c"),
            "-o",
            str(output),
        ],
        check=True,
    )


def api(threshold, fields):
    return f"""/* Pass consecutive 20 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. Returns -1 while waiting.
   First decision after 50 blocks, then one per 25 blocks. The optional score is not a probability. */
#ifndef DOG_H
#define DOG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {{
#endif
#define DOG_THRESHOLD ({int(threshold)})
typedef struct {{
{fields}
}} Dog;
void dog_reset(Dog *state);
int dog_feed(Dog *state, const int16_t pcm[320], int *score);
#ifdef __cplusplus
}}
#endif
#endif
"""
