"""Generate the C integer tables, shared thresholds and per-network score rules."""

import shutil

from audio4 import ROOT, loadjson
from support import FRONT, LEVELS, MODES, check_frozen, rules_dir


def table(name, rows):
    data = "\n".join("    " + ", ".join(map(str, row)) + "," for row in rows)
    return f"static const uint8_t {name}[] = {{\n" + data + "\n};\n"


def emit():
    meta = check_frozen()
    out = rules_dir()
    for f in ("frontend.hpp", "gate_features.h"):
        shutil.copyfile(ROOT / "src" / f, out / f)
    for k in FRONT:
        cfg = loadjson(ROOT / "models" / (k + ".json"))
        s = "/* Generated from the frozen " + k + " model. */\n"
        s += (
            "#define RULE_DEPTH "
            + str(cfg["depth"])
            + "\n#define RULE_COUNT "
            + str(cfg["count"])
            + "\n"
        )
        s += "#define CARRY_MARGIN " + str(cfg["margin"]) + "\n"
        if "frame" in cfg:
            s += "#define SUBFRAMES " + str(len(cfg["frame"])) + "\n"
            s += table("frame_rules", cfg["frame"])
        s += table("window_rules", cfg["trees"])
        (out / (k + "_table.h")).write_text(s)
    h = "#pragma once\n"
    for r in LEVELS:
        a = meta["gates"]["raw"][str(r)]["cut"]
        b = meta["gates"]["mel"][str(r)]["cut"]
        h += f"#define PCM_CUT_{r} ({a})\n#define MEL_CUT_{r} ({b})\n"
    (out / "cuts.h").write_text(h)
    for m in MODES:
        spec = meta["networks"][m]
        s = "#pragma once\n#include <stdint.h>\n"
        s += f'constexpr const char *kModelName = "{m}";\n'
        s += f"constexpr int kArena = {20 if m == 'compact' else 32} * 1024;\n"
        s += f"constexpr float kScale = {spec['output'][0]:.12g}f;\nconstexpr int kZero = {spec['output'][1]};\n"
        s += f"constexpr float kThreshold = {spec['cut']:.12g}f;\n"
        s += f"constexpr bool kIntegerCut = {'true' if m == 'adapted' else 'false'};\nconstexpr int kCutQ = {spec.get('cutq', 0)};\n"
        for k in FRONT:
            a = spec[k]["fused"]
            s += f"constexpr int k{k.title()}Alpha = {a['alpha32']}, k{k.title()}Cut = {a['cut32']};\n"
        (out.parent / "profiles" / m / "profile.hpp").write_text(s)


if __name__ == "__main__":
    emit()
