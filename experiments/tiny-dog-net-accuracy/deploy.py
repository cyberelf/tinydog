"""Write production firmware profiles. Host frontend check uses development data."""

import json
import subprocess

import numpy as np
from audio_data import ROOT, R, feat, read, sample, transform
from predict import lite

MODES = ["level", "volume", "mel", "local", "edge", "clean", "focus", "norm", "flank"]


def testpcm():
    a = []
    state = 123
    for i in range(16000):
        state = (1664525 * state + 1013904223) % 2**32
        a.append((state >> 16) - 32768)
    return np.array(a, dtype="int16")


def check(front, pcm, info):
    scale, zero = info["input"]
    mode = info["mode"]
    got = subprocess.check_output(
        ["./check", str(scale), str(zero), str(MODES.index(mode))], input=pcm.tobytes()
    )
    got = np.frombuffer(got, dtype="int8").reshape(-1, 49, 64)
    ref = np.clip(np.rint(transform(front, mode) / scale) + zero, -128, 127)
    diff = np.abs(ref - got)
    assert diff.max() <= 2
    return dict(
        count=diff.size, differences=int((diff != 0).sum()), max=int(diff.max())
    )


def make(prof, spec, pcm):
    folder = ROOT / "esp32" / "profiles" / prof
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.glob("slot*.tflite"):
        p.unlink()
    x = feat(pcm.astype("f") / 32768.0)
    tests = {}
    definitions = []
    models = []
    for j, (name, info) in enumerate(spec["models"].items()):
        w = (ROOT / "models" / (name + ".tflite")).read_bytes()
        (folder / f"slot{j}.tflite").write_bytes(w)
        tests[name] = check(x, pcm, info)
        y = lite(w, transform(x[:1], info["mode"]))[0]
        scale, zero = info["output"]
        nums = ",".join(str(int(round(r / scale + zero))) for r in y)
        definitions.append(
            f'extern const unsigned char slot{j}[] asm("_binary_slot{j}_tflite_start");'
        )
        models.append(
            "    {slot%d,Mode::%s,%s,%.9ff,%d,{%s}}"
            % (
                j,
                info["mode"],
                str(info["kind"] == "breed").lower(),
                info["weight"],
                len(y),
                nums,
            )
        )
    temporal = json.loads((R / "temporal.json").read_text())[prof]["selected"]
    alert = json.loads((R / "alerts.json").read_text())[prof]
    header = [
        "#pragma once",
        *definitions,
        "static const Network nets[]={",
        ",\n".join(models),
        "};",
        f"constexpr float kThreshold={spec['threshold']:.10f}f;",
        f"constexpr float kAlpha={temporal['alpha']:.10f}f;",
        f"constexpr int kConsecutive={alert['n']};",
        f"constexpr float kAlert={alert['threshold']:.10f}f;",
        f"constexpr float kDelayed={temporal['threshold']:.10f}f;",
        "constexpr unsigned kArena=" + str(32 if prof == "accuracy" else 20) + "*1024;",
    ]
    (folder / "profile.hpp").write_text("\n".join(header) + "\n")
    print(prof, tests, flush=True)
    return tests


if __name__ == "__main__":
    rows = [
        r for r in read("windows.csv") if int(r["split"]) >= 0 and int(r["split"]) < 6
    ]
    ids = np.random.default_rng(421).choice(len(rows), 128, replace=False)
    pcm = np.stack(
        [testpcm()] + [np.rint(sample(rows[j]) * 32768).astype(np.int16) for j in ids]
    )
    val = {
        p: make(p, json.loads((ROOT / f).read_text()), pcm)
        for p, f in [("accuracy", "model.json"), ("compact", "compact.json")]
    }
    (R / "frontend.json").write_text(json.dumps(val, indent=2) + "\n")
