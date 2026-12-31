"""Render one self-contained C99 implementation and measure its ESP32 sections."""

import os
import shutil
import subprocess
from pathlib import Path

from audio4 import ROOT
from seeds import FRAME, frame_bank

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


def fixed(text, spec):
    keep = True
    result = []
    for line in text.splitlines():
        if line.startswith("#ifndef BARK_FEATURES"):
            continue
        if line.startswith("#if ") and "SPECTRAL" in line:
            keep = bool(spec) if "!" not in line else not bool(spec)
        elif line.startswith("#else"):
            keep = not keep
        elif line.startswith("#endif"):
            keep = True
        elif keep:
            result.append(line)
    return "\n".join(result) + "\n"


def packed(name, rules):
    rows = [",".join(map(str, a)) for a in rules]
    return "static const U " + name + "[]={\n    " + ",\n    ".join(rows) + "\n};\n"


def render(folder, threshold, rules, depth, bank=None, first=0):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    spec = int(bank not in (None, "nano", "micro"))
    buf = 4000 if spec else (400 if bank == "nano" else 800)
    extra = "    uint8_t score[50];\n" if spec else ""
    header = api(threshold, f"    uint8_t f[{buf}];\n{extra}    uint8_t ready;")
    body = '#include "dog.h"\n#define SPECTRAL ' + str(spec) + "\n"
    features = (
        (SRC / "features.h")
        .read_text()
        .replace('#include "sine.h"', (SRC / "sine.h").read_text())
    )
    if bank == "nano":
        features = (SRC / "nano.h").read_text()
    body += fixed(features, spec) + (SRC / "program.h").read_text() + "\n"
    body += (
        "enum { WDEPTH="
        + str(depth)
        + ", WCOUNT="
        + str(len(rules))
        + " };\n"
        + packed("wrules", rules)
    )
    if spec:
        fr = frame_bank(bank)[:first]
        body += (
            "enum { FDEPTH="
            + str(FRAME[bank][0])
            + ", FCOUNT="
            + str(len(fr))
            + " };\n"
            + packed("frules", fr)
        )
    body += "void dog_reset(Dog *d){d->ready=0;}\n"
    engine = (SRC / "engine.h").read_text()
    stream = fixed(engine[engine.index("int dog_push(") :], spec)
    if not spec:
        # Reject nearly unchanging PCM and single sparse clicks in the lag-only variant.
        key = "win[7] <= 4" if bank == "nano" else "win[56] < 2"
        stream = stream.replace(
            "        if(raw)", f"        if({key})value=-32768;\n        if(raw)"
        )
    body += stream
    (folder / "dog.c").write_text(body)
    (folder / "dog.h").write_text(header)
    return buf + 1 + 50 * spec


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


def build_host(src, output, feed=False):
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
            str(ROOT / "tools" / ("verify_feed.c" if feed else "verify.c")),
            "-o",
            str(output),
        ],
        check=True,
    )


def short(folder, threshold, gene, peak=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    assert (
        max(map(abs, gene[:11])) <= 31 and min(gene[11:]) >= 0 and max(gene[11:]) <= 240
    )
    # Share the same public API as the table-driven programs.
    text = api(threshold, "    int hi;" if peak else "    int hi,lo,total;")
    (folder / "dog.h").write_text(text)
    coeff = ",".join(map(str, gene[:8]))
    centers = ",".join(map(str, gene[11:]))
    c = f"""#include "dog.h"
static const int8_t coef[8]={{{coeff}}};
static const uint8_t center[8]={{{centers}}};
enum {{ TOP={gene[8]}, BOTTOM={gene[9]}, SUM={gene[10]} }};

"""
    if peak:
        assert gene[8:11] == [1, 0, 0]
        c = c[: c.index("enum")]
    (folder / "dog.c").write_text(
        c + (SRC / ("peak.c" if peak else "short.c")).read_text()
    )
    return 4 if peak else 12


def api(threshold, fields):
    return f"""/* Pass consecutive 500 ms blocks of signed mono PCM at 16 kHz.
   Declare a separate Dog for each recording. First call returns -1 (warm-up).
   Subsequent calls return 0 or 1. The optional score is not a probability. */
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
int dog_push(Dog *state, const int16_t pcm[8000], int *score);
#ifdef __cplusplus
}}
#endif
#endif
"""
