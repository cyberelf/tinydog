import json
from pathlib import Path

import numpy as np
from audio_data import transform
from detect import reduce_scores
from int8 import package, run
from nets import binary


def convert():
    d = np.load("detect.npz")
    x = d["x"]
    tr = d["fold"] == 5
    va = d["fold"] == 6
    y = d["y"][va]
    out = {}
    for p in sorted(Path(".").glob("d_*.npz")):
        key = p.stem[2:]
        arch, mode, kind = key.rsplit("_", 1)[0].split("-")
        buf, meta = package(
            p, arch, mode, "frame" if kind in ("frame", "kd") else "detect", x[tr]
        )
        Path("d_" + key + ".tflite").write_bytes(buf)
        z, _ = run(buf, transform(x[va], mode))
        np.save("val_d_" + key + ".npy", z)
        threshold, m = binary(reduce_scores(z), y)
        meta.update(
            f1=float(m[0]),
            precision=float(m[1]),
            recall=float(m[2]),
            threshold=threshold,
        )
        print(key, meta["bytes"], threshold, m, flush=True)
        out[key] = meta
    Path("detect_meta.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    convert()
