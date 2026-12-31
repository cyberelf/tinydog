"""Run the portable C++ microphone front end on the whole test set and compare desktop INT8."""

import json
import subprocess

import numpy as np
from audio_data import ROOT, R, read, sample
from deploy import MODES
from predict import combine, lite
from temporal import PROFILES


def run():
    rows = [
        r
        for name in ["windows.csv", "more_windows.csv"]
        for r in read(name)
        if r["split"] == "-1"
    ]
    raw = np.stack([np.rint(sample(r) * 32768).astype("int16") for r in rows])
    ref = dict(np.load(R / "predictions.npz"))
    comparisons = {}
    all_outputs = {}
    features = {}
    for key, f in PROFILES.items():
        spec = json.loads((ROOT / f).read_text())
        diff = {}
        scores = {}
        for name, m in spec["models"].items():
            scale, zero = m["input"]
            mode = m["mode"]
            k = (scale, zero, mode)
            if k not in features:
                opts = ["./check", str(scale), str(zero), str(MODES.index(mode))]
                q = np.frombuffer(
                    subprocess.check_output(opts, input=raw.tobytes()), dtype="int8"
                ).reshape(len(raw), 49, 64)
                features[k] = (q.astype("f") - zero) * scale
            if name not in all_outputs:
                buf = (ROOT / "models" / (name + ".tflite")).read_bytes()
                a = lite(buf, features[k])
                s, z = m["output"]
                all_outputs[name] = np.rint(a / s + z).astype("int8")
            s, z = m["output"]
            scores[name] = (all_outputs[name].astype("f") - z) * s
            err = np.abs(all_outputs[name].astype(int) - ref[name])
            diff[name] = dict(
                differences=int(np.sum(err != 0)),
                total=err.size,
                max_error=int(err.max()),
            )
        dog, z = combine(spec, scores)
        cut = spec["threshold"]
        mask = ref["b"] >= 0
        new = np.argsort(-z[mask], kind="stable")[:, :2]
        old = np.argsort(-ref[key + "_logits"][mask], kind="stable")[:, :2]
        y = ref["y"]
        d = dog[640:4134] >= cut
        h = new == ref["b"][mask, None]
        comparisons[key] = dict(
            models=diff,
            decision_differences=int(
                np.sum((dog >= cut) != (ref[key + "_score"] >= cut))
            ),
            breed_order_differences=int(np.sum((new != old).any(1))),
            original_top1=int(h[:640, 0].sum()),
            original_top2=int(h[:640].sum()),
            tp=int((d & y).sum()),
            fp=int((d & ~y).sum()),
        )
        print(key, comparisons[key], flush=True)
    (R / "cpp_frontend.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    np.savez_compressed(R / "cpp_logits.npz", **all_outputs)


if __name__ == "__main__":
    run()
