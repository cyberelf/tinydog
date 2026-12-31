"""Exercise exactly the streaming C/C++ deployment code on original continuous audio."""

import ctypes as c
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from audio4 import ROOT, R, digest, dump
from extract import features
from freeze import blend
from prepare6 import index, pcm
from support import FRONT, MODES, PARTS, check_frozen, ptr, rules_dir
from toolchain import measure


def compile_stream(work, kind, r, mode):
    folder = Path(work)
    inc = rules_dir()
    name = f"{kind}_{r}_{mode}"
    so = (folder / (name + ".so")).resolve()
    obj = folder / (name + ".o")
    args = [
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-I" + str(inc),
        "-I" + str(inc.parent / "profiles" / mode),
        "-DDOG_RAW=" + str(int(kind == "raw")),
        "-DDOG_RECALL=" + str(r),
    ]
    subprocess.run(
        [
            os.getenv("CC", "cc"),
            "-std=c99",
            *args,
            "-c",
            str(inc / "gate.c"),
            "-o",
            str(obj),
        ],
        check=True,
    )
    subprocess.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            *args,
            "-shared",
            str(ROOT / "tools/replay.cc"),
            str(obj),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = c.CDLL(str(so))
    lib.vote.restype = None
    return lib


def run_clip(lib, x, bypass=False):
    size = len(x) - 1
    g = np.empty(size, "i")
    keep = np.empty(size, "u1")
    q = np.empty((size, 3136), "i1")
    assert lib.replay(ptr(x), len(x), ptr(q), ptr(g), ptr(keep), int(bypass)) == size
    return q, g, keep.astype(bool)


def compare(lib, name, kind, r, d, cfg):
    mode = cfg["networks"][name]
    g = d[kind]
    out = np.empty((len(g), 3), "i")
    lib.vote(len(g), ptr(d[name + "_logits"]), ptr(g), ptr(out))
    assert np.array_equal(out[:, 0], d[name])
    assert np.array_equal(out[:, 1], d[name + "_base"])
    f = mode[kind]["fused"]
    expected = blend(d[name], g, f["alpha32"]) >= f["cut32"]
    assert np.array_equal(out[:, 2], expected if r == 990 else np.full(len(g), -1))


def size_gate(td, kind):
    folder = Path(td)
    for p in rules_dir().glob("*.h"):
        shutil.copyfile(p, folder / p.name)
    source = rules_dir() / "gate.c"
    (folder / "dog.c").write_text(
        "#define DOG_RAW " + str(int(kind == "raw")) + "\n" + source.read_text()
    )
    info = measure(folder)
    info["object_sha256"] = digest(folder / "dog.o")
    return info


def main():
    cfg = check_frozen()
    audit = {}
    with tempfile.TemporaryDirectory(prefix="dogs_") as td:
        for kind in FRONT:
            a = audit[kind] = size_gate(td, kind)
            a["streams"] = {}
            for r in (990, 1000):
                libs = {mode: compile_stream(td, kind, r, mode) for mode in MODES}
                lib = libs["accuracy"]
                a["state_bytes"] = lib.state_size()
                a["pipeline_bytes"] = lib.instance_size()
                a["streams"][str(r)] = {}
                for k in PARTS:
                    d = dict(np.load(R / (k + "_scores.npz")))
                    for mode, other in libs.items():
                        compare(other, mode, kind, r, d, cfg)
                    m = index(k)
                    starts = np.flatnonzero(m["offsets"] == 0)
                    x = pcm(k)
                    qref = features(k, "int8")
                    active = 0
                    cold = 0
                    for i, j in zip(starts, np.r_[starts[1:], len(d[kind])]):
                        buf = x[m["right"][i] - 1 : m["right"][j - 1] + 1]
                        q, g, on = run_clip(lib, buf)
                        assert np.array_equal(g, d[kind][i:j]), (k, kind, i)
                        assert np.array_equal(
                            on, g >= cfg["gates"][kind][str(r)]["cut"]
                        )
                        assert np.array_equal(q[on], qref[i:j][on]), (k, kind, i)
                        active += int(on.sum())
                        cold += int((on & np.r_[True, ~on[:-1]]).sum())
                    n = len(d[kind])
                    fft = 25 * n + 24 * len(starts)
                    used = 25 * active + 24 * cold if kind == "raw" else fft
                    a["streams"][str(r)][k] = {
                        "checked": n,
                        "neural_inputs_verified": active,
                        "full_fft_frames": fft,
                        "executed_fft_frames": used,
                        "starts_after_rejection_or_reset": cold,
                    }
                    print(kind, r, k, n, active, fft, used, "matched", flush=True)
            print(
                kind,
                a["bytes"],
                a["stack_upper"],
                a["state_bytes"],
                a["pipeline_bytes"],
                flush=True,
            )
    dump(R / "stream.json", audit)


if __name__ == "__main__":
    main()
