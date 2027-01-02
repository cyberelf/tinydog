"""Recompute V5 home scores from PCM, without reusing the archived decisions."""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

T = Path(os.environ["T"])
ROOT = Path(os.environ["P"])
E = ROOT / "experiments"
B = ROOT.parent / "dog-esp32-v5"
sys.path[:0] = [str(E / "dog-esp32-v5-post"), str(E / "dog-esp32-v1/tools")]
import replay  # noqa: E402
from prepare import clips  # noqa: E402
from restore import signals  # noqa: E402


def inputs(p):
    if p == "fresh":
        with np.load(ROOT.parent / "dog-cascade-v1/results/fresh_scores.npz") as a:
            order = {
                Path(x).name: i for i, x in enumerate(a["paths"][a["offsets"] == 0])
            }
        for name, w in signals("fresh"):
            yield order.pop(name), np.rint(w * 32768).clip(-32768, 32767).astype("<i2")
        assert not order
    else:
        if p == "anonymous72":
            excluded = {
                i
                for i, x in enumerate(
                    json.loads(
                        (E / "dog-teacher-v72/results/anonymous72.json").read_text()
                    )
                )
                if not x["keep"]
            }
        else:
            excluded = set(
                json.loads((E / "dog-teacher-v14/results/clean14.json").read_text())[
                    "exclude"
                ][p]
            )
        n = 0
        for i, data in enumerate(clips(p)):
            if i not in excluded:
                yield n, data
                n += 1


def run(p):
    profile = B / "profiles/home"
    for filename, digest in json.loads((B / "native.json").read_text())["home"].items():
        assert hashlib.sha256((profile / filename).read_bytes()).hexdigest() == digest
    d, h, _, _ = replay.inputs("home", p, 5)
    dst = T / "audio" / p
    dst.mkdir(exist_ok=True, parents=True)

    def one(job):
        i, pcm = job
        assert len(pcm) == round(d.sec[i] * 16000)
        lo, hi = d.starts[i], d.ends[i]
        out = subprocess.run(
            [
                str(profile / "tinydog-macos-arm64"),
                str(profile / "dog.tflite"),
                "61440",
                "106496",
            ],
            input=pcm.tobytes(),
            check=True,
            capture_output=True,
        )
        rows = list(csv.DictReader(io.StringIO(out.stdout.decode())))
        values = np.array([float(a["score"]) for a in rows], dtype="<f4")
        assert len(values) == hi - lo
        assert np.isfinite(values).all()
        pcm.tofile(dst / f"{i}.pcm")
        return i, values

    scores = np.empty(len(h), dtype="<f4")
    seen = set()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, v in pool.map(one, inputs(p)):
            assert i not in seen
            seen.add(i)
            scores[d.starts[i] : d.ends[i]] = v
            if len(seen) % 200 == 0:
                print("processed", p, len(seen), flush=True)
    assert len(seen) == len(d.starts)
    scores.tofile(dst / "actual.f32")
    print(
        "checked",
        p,
        len(seen),
        len(scores),
        "max_error",
        np.abs(scores - h[:, -1]).max(),
        flush=True,
    )


if __name__ == "__main__":
    for part in sys.argv[1:]:
        run(part)
