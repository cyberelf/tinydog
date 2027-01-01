"""Reconstruct one whole development recording and run it through a clean cache."""

import argparse
import contextlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from cache11 import index, waves
from learning import save
from run67 import RES, classify, predict


def single(
    branch,
    assets,
    v8,
    scratch,
    device,
    *,
    compute=predict,
    classify=classify,
    dest=RES,
    version=67,
):
    p = "cal" if branch == "home" else "valid"
    z = classify(p, branch)
    # Deterministically choose a nontrivial, multi-window clip by prediction only.
    offset = 0
    best = 0
    for i, (_, n, l, r) in enumerate(index(p)["files"]):
        k = max(1, 1 + (n - 16000) // 8000)
        a = z[offset : offset + k]
        if (a > 0.1).any() and (a < -0.1).any() and k >= 6:
            best = i
            break
        offset += k
    else:
        raise ValueError("no test case")
    w = next(s for i, (_, s) in enumerate(waves(p)) if i == best)
    with tempfile.TemporaryDirectory(dir=scratch) as root:
        file = Path(root) / "anonymous.wav"
        sf.write(file, w, 16000, subtype="FLOAT")
        with contextlib.redirect_stdout(sys.stderr):
            rows = compute(file, branch, device, assets, v8, scratch)
    b = np.array([r["margin"] for r in rows])
    if len(a) != len(b) or not np.isfinite(b).all():
        raise ValueError("length")
    summary = dict(
        windows=len(a),
        maximum=float(abs(a - b).max()),
        mean=float(abs(a - b).mean()),
        flips=int(((a >= 0) != (b >= 0)).sum()),
        device=device,
    )
    print(branch, summary, flush=True)
    if summary["flips"]:
        raise ValueError("wrong decisions")
    save(summary, dest / (branch + f"_single{version}.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branch", choices=["home", "voice"])
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--scratch", type=Path)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    single(a.branch, a.assets, a.v8, a.scratch, a.device)
