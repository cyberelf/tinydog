"""Run TinyDog V13 on any audio file readable by libsndfile."""

import argparse
import contextlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[1:1] = [str(ROOT.parent / f"dog-teacher-v{v}") for v in (12, 11, 8, 6, 10)]


def predict_file(
    path,
    branches=("room13",),
    device="cpu",
    scratch=None,
    assets=None,
    v8=None,
    v10=None,
):
    import torch
    from audio4 import signal
    from prepare11 import write_pcm
    from run13 import execute
    from seal13 import locked, roots

    torch.set_num_threads(2)
    paths = roots(v8, v10)
    cfg = locked(paths)
    assets = Path(assets or ROOT / "assets").resolve()
    if not branches or not set(branches) <= set(cfg):
        raise ValueError("unknown mode")
    x = signal(Path(path).resolve())
    if not len(x):
        raise ValueError("empty recording")
    with (
        tempfile.TemporaryDirectory(prefix="tinydog-v13-", dir=scratch) as out,
        contextlib.chdir(out),
        contextlib.redirect_stdout(sys.stderr),
    ):
        write_pcm("input", [("input.wav", x)])
        scores = execute(
            "input", {k: cfg[k] for k in branches}, assets, paths["v8"], device
        )
    return len(x), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--branch", nargs="+", default=["room13"])
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    for key in ("scratch", "assets", "v8", "v10"):
        ap.add_argument("--" + key, type=Path)
    a = ap.parse_args()
    n, z = predict_file(a.file, a.branch, a.device, a.scratch, a.assets, a.v8, a.v10)
    print("start_s,end_s," + ",".join(k + "_margin," + k for k in z))
    for j, r in enumerate(zip(*z.values(), strict=True)):
        print(
            f"{j / 2:.1f},{min(j / 2 + 1, n / 16000):.6f},"
            + ",".join(f"{v:.8f},{int(v >= 0)}" for v in r)
        )


if __name__ == "__main__":
    main()
