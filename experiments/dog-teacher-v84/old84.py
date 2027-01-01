"""Recover V12 on the V72 historical development sample for a same-audio comparison."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from cache11 import index
from fit12 import boundaries
from learning import save
from lock72 import TAG, forbid, sha
from run12 import execute
from seal12 import FROZEN, locked, roots

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOCAL = Path("local84")


def run(args):
    sys.addaudithook(forbid)
    q = locked(roots(args.v8, args.v10))
    m = index(TAG)["files"]
    if len(m) != 692 or any(a[0] != "clip.wav" for a in m):
        raise ValueError("manifest")
    g, st = boundaries(TAG)
    z = execute(
        TAG, {"room12": q["room12"]}, args.assets, args.v8, args.device, already=True
    )["room12"]
    assert z.shape == g.shape and np.isfinite(z).all() and len(z) == 13022
    LOCAL.mkdir(exist_ok=True)
    y = LOCAL / "room12.npy"
    if y.is_file():
        np.testing.assert_allclose(z, np.load(y), atol=1.0e-7, rtol=0)
    else:
        np.save(y, z)
    save(
        dict(
            rule="room12",
            original=sha(FROZEN),
            cache=sha(y),
            files=len(st),
            windows=len(z),
        ),
        RES / "control84.json",
    )
    print("checked", len(z), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", required=True, type=Path)
    ap.add_argument("--v10", required=True, type=Path)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", default="mps")
    torch.set_num_threads(2)
    run(ap.parse_args())
