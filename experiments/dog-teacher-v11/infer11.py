"""Offline file inference. Labels and file metadata never enter the detector."""

import argparse
import contextlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[1:1] = [str(ROOT.parent / f"dog-teacher-v{v}") for v in (8, 6, 10)]


def legacy(wave, device, v8, part):
    import numpy as np
    from baselines import build_scores, names
    from cache11 import CACHE
    from inference import Detector

    base = CACHE / part
    z = Detector(device).scores(wave, with_context=True)["temporal"]
    old = build_scores(
        names(part),
        *[
            np.load(base / (k + ".npy"))
            for k in ("atst", "passt", "mn10", "mn40", "yam")
        ],
        z,
        v8,
    )
    np.savez(base / "legacy.npz", **old)


def predict_file(
    path, branches, device="cpu", scratch=None, assets=None, v8=None, v10=None
):
    import torch
    from audio4 import signal
    from encode11 import compute_all
    from predict11 import all_scores, locked, names
    from prepare11 import write_pcm

    torch.set_num_threads(2)
    v8 = Path(v8 or ROOT.parent / "dog-teacher-v8").resolve()
    v10 = Path(v10 or ROOT.parent / "dog-teacher-v10").resolve()
    assets = Path(assets or ROOT / "assets").resolve()
    wave = signal(Path(path).resolve())
    cfg = locked()
    if not set(branches) <= set(names(cfg)):
        raise ValueError("unsupported mode")
    with (
        tempfile.TemporaryDirectory(prefix="tinydog-infer-", dir=scratch) as d,
        contextlib.chdir(d),
        contextlib.redirect_stdout(sys.stderr),
    ):
        part = "input"
        write_pcm(part, [("input.wav", wave)])
        compute_all(part, v8, device, assets)
        if "fused11" in branches:
            legacy(wave, device, v8, part)
        scores = all_scores(part, cfg, branches, v10, device)
    return len(wave), scores


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--branch", nargs="+", default=["room11"])
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    for name in ("scratch", "assets", "v8", "v10"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    n, raw = predict_file(a.file, a.branch, a.device, a.scratch, a.assets, a.v8, a.v10)
    print("start_s,end_s," + ",".join(k + "_margin," + k for k in raw))
    for i, values in enumerate(zip(*raw.values(), strict=True)):
        t = i * 0.5
        print(
            f"{t:.1f},{min(n / 16000, t + 1):.6f},"
            + ",".join(f"{x:.7f},{int(x >= 0)}" for x in values)
        )


if __name__ == "__main__":
    cli()
