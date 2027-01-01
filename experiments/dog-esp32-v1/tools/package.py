"""Emit a matching C++ temporal classifier and deterministic startup reference."""

import ctypes
import hashlib
import shutil
import subprocess
import sys

import numpy as np
from contrast import normalize
from score90 import T, final, input_features, load, params


def signal():
    state = 37681
    raw = []
    for i in range(4 * 8000):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        noise = (state >> 16) - 32768
        # Integer division toward zero on the target.
        sample = int(noise / (5 if i < 16000 else 29))
        raw.append(
            sample + ((4200 if (i // 25) % 2 else -4200) if 7100 < i < 18600 else 0)
        )
    return np.array(raw, dtype="i2")


def package(name):
    folder = T / name
    folder.mkdir(exist_ok=True)
    cfg = load(name)
    io = load(name + "_io")
    choice = load(name + "_choice")
    head = params(name)
    raw = signal()
    front = ctypes.CDLL(str(T / "mel.so"))
    front.extract.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    xx = np.empty((3, 96, 64), "i1")
    assert front.extract(raw.ctypes.data, len(raw), xx.ctypes.data) == 3
    data = np.concatenate([xx[0, :48][None], xx[:, 48:]])
    if cfg.get("planes") == 2:
        data = normalize(data)
    inp = np.asarray(io["table"], dtype="i1")[data.astype("i") + 128]
    path = T / (name + ".tflite")
    assert io["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rc = subprocess.run(
        [
            str(T / "micro"),
            str(path),
            str(cfg.get("persistent_kib", 60) * 1024),
            str(cfg.get("work_kib", 104) * 1024),
        ],
        input=inp.tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    y = np.frombuffer(rc.stdout, "i1").reshape(4, 6, cfg["hidden"])
    ref = final(input_features(y[1:], np.zeros(3), cfg["past"]), head)

    def fl(x):
        return float(np.float32(x)).hex() + "f"

    with (folder / "params.hpp").open("w") as f:

        def emit(typ, name, vals):
            text = [
                fl(v) if typ == "float" else str(int(v))
                for v in np.asarray(vals).reshape(-1)
            ]
            print("constexpr", typ, name + "[] = {", file=f)
            for j in range(0, len(text), 32):
                print(",".join(text[j : j + 32]) + ",", file=f)
            print("};", file=f)

        if cfg.get("planes") == 2:
            assert cfg["cache_bytes"] == 3 * cfg["hidden"]
            print("#define TINYDOG_CONTRAST 1", file=f)
            print(f"#define TINYDOG_READ_UNITS {cfg['widths'][-1]}", file=f)
            print(f"#define TINYDOG_WORK_KIB {cfg['work_kib']}", file=f)
            print(f"#define TINYDOG_PERSISTENT_KIB {cfg['persistent_kib']}", file=f)
            print(f"#define TINYDOG_CACHE_BYTES {cfg['cache_bytes']}", file=f)
        elif "cache_bytes" in cfg:
            assert cfg["cache_bytes"] in (192, 3072, 6144)
            # Dual arena sizes for the released ESP32 graphs, in KiB.
            work, persistent = {70: (80, 28), 7: (84, 32), 9: (84, 44)}.get(
                cfg["tap"], (104, 60)
            )
            print(f"#define TINYDOG_WORK_KIB {work}", file=f)
            print(f"#define TINYDOG_PERSISTENT_KIB {persistent}", file=f)
            print(f"#define TINYDOG_CACHE_BYTES {cfg['cache_bytes']}", file=f)
        print("#pragma once\n#include <cstdint>\nnamespace tinydog {", file=f)
        print(
            f"constexpr int kChannels = {cfg['hidden']}, kHistory = {cfg['past']};",
            file=f,
        )
        print(
            "constexpr float kUnified = {}, kHome = {}, kVoice = {};".format(
                fl(choice["common"]),
                fl(choice["cuts"]["cal"]),
                fl(choice["cuts"]["valid"]),
            ),
            file=f,
        )
        for key in ["input", "state", "output"]:
            sc, zero = io[key]
            print(f"constexpr float k{key.title()}Scale = {fl(sc)};", file=f)
            print(f"constexpr int k{key.title()}Zero = {zero};", file=f)
        emit("int8_t", "kMel", io["table"])
        emit("int8_t", "kDense", head["w"])
        emit("float", "kScale", head["alpha"])
        emit("float", "kBias", head["bias"])
        emit("int8_t", "kOut", head["w2"])
        emit("float", "kOutScale", head["scale"])
        emit("float", "kOutBias", head["b2"])
        emit("float", "kExpected", ref)
        print("}", file=f)
    shutil.copyfile(path, folder / "dog.tflite")
    print(name, io["bytes"], sum(d.nbytes for d in head.values()), ref, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        package(n)
