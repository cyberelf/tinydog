"""Run the original and normalized input with identical cutoffs on a local sound file."""

import argparse
from pathlib import Path

import numpy as np
from frontend import VARIANTS
from runner import TEACHERS, Teachers, thresholds


def predict(path, teacher="v2_context", variant="rms"):
    if teacher not in TEACHERS or variant not in VARIANTS:
        raise ValueError("Unknown model or input processing")
    from blind import signal

    samples = signal(Path(path))
    net = Teachers()
    cut = thresholds()[teacher]
    outputs = []
    for name in ("raw", variant):
        _, t, values = net.score({"input": samples}, name)
        outputs.append(values[teacher])
    scores = np.column_stack([*outputs, np.mean(outputs, axis=0)])
    return t / 16000, scores, (scores >= cut).astype(int)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--teacher", choices=TEACHERS, default="v2_context")
    p.add_argument("--variant", choices=VARIANTS[1:], default="rms")
    o = p.parse_args()
    t, z, hits = predict(o.audio, o.teacher, o.variant)
    print(
        f"start_s,raw_score,{o.variant}_score,avg_score,raw_dog,{o.variant}_dog,avg_dog"
    )
    for s, row, y in zip(t, z, hits):
        print(f"{s:.2f}", *(f"{v:.7f}" for v in row), *y, sep=",")
