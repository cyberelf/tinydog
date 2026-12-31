"""Host C++ inference parity with the selected TensorFlow Lite model."""

import json
import subprocess
from pathlib import Path

import numpy as np
from audio_data import feat, transform
from embed import ROOT, flat


def main():
    key, meta, it = flat()
    exe = Path.cwd() / "edge-test"
    subprocess.run(
        [
            "clang++",
            "-O3",
            "-std=c++11",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(ROOT / "check_cpp.cc"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    si, zi = meta["input"]
    so, zo = meta["output"]

    def predict(w):
        x = transform(feat(w / np.float32(32768.0)), meta["mode"])
        u = np.clip(np.rint(x / si) + zi, -128, 127).astype("int8")
        y = []
        for frame in u:
            it.set_tensor(inp["index"], frame[None, :, :, None])
            it.invoke()
            y.append(it.get_tensor(out["index"]).ravel())
        vals = np.stack(y)
        d = (vals.astype("f") - zo) * so
        return u, vals, d.max(-1) * 0.75 + d.mean(-1) * 0.25

    def run(w, *args):
        a = subprocess.run(
            [str(exe), *args], input=w.tobytes(), capture_output=True, check=True
        )
        return a.stdout, int(a.stderr.decode().strip().split("=")[1])

    def stats(y, v):
        assert v.shape == y.shape
        return {
            "count": len(v),
            "max_score_error": float(np.max(abs(v - y))),
            "flips": int(((v >= meta["threshold"]) != (y >= meta["threshold"])).sum()),
        }

    blocks = []
    for k in ["test", "cal", "fresh", "desed"]:
        a = np.load(k + "_pcm.npy", mmap_mode="r")
        ix = np.linspace(0, len(a) - 1, 256).astype(int)
        blocks.append(a[ix])
    pcm = np.clip(np.rint(np.concatenate(blocks) * 32768), -32768, 32767).astype("<i2")
    x, z, y = predict(pcm)
    raw, size = run(x, "features")
    direct = np.frombuffer(raw, dtype=np.int8).reshape(z.shape)
    ans = {
        "model": key,
        "detector_bytes": size,
        "logits": z.size,
        "logit_mismatch": int((z != direct).sum()),
        "logit_max_diff": int(abs(z.astype(int) - direct).max()),
    }
    raw, _ = run(pcm)
    ans["windows"] = stats(y, np.frombuffer(raw, dtype="f"))
    raw, _ = run(pcm[:32], "stream")
    _, _, expect = predict(
        np.lib.stride_tricks.sliding_window_view(pcm[:32].ravel(), 16000)[::8000]
    )
    ans["stream"] = stats(expect, np.frombuffer(raw, dtype="f"))
    print(ans)
    (ROOT / "results/cpp_check.json").write_text(json.dumps(ans, indent=2))
    assert (
        ans["logit_mismatch"] == 0
        and ans["windows"]["flips"] == 0
        and ans["stream"]["flips"] == 0
    )


if __name__ == "__main__":
    main()
