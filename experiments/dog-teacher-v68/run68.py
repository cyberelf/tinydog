"""One-file V51/V52 inference using the development-fitted V68 rules."""

import argparse
import json
from pathlib import Path

from model68 import ROOT, classify, keys

import run67
from cache11 import CACHE


def names(branch):
    clip, where, extra = keys(branch)
    return sorted({k.removeprefix("max/") for k in clip + sum(where, []) + extra})


def prepare(p, branch, assets, v8, device):
    run67.prepare(p, branch, assets, v8, device)
    cache = CACHE / p
    if branch == "home":
        if not (cache / "separated27.done").is_file():
            from semantic import Semantic
            from streams27 import produce, separate

            produce(
                p,
                separate("mlx" if device == "mps" else "cpu"),
                Semantic(v8 / "yamnet.h5", device),
            )
    else:
        if not (cache / "eff18.npy").is_file():
            import efficient18

            efficient18.compute(efficient18.Model(assets / "eff18", 1), p)
        if not (cache / "speech29.npy").is_file():
            from encode29 import Bank, encoder, run, weights

            if not Path("models").exists():
                Path("models").symlink_to(assets.resolve(), target_is_directory=True)
            if (Path("models") / "whisper29").resolve() != (
                assets / "whisper29"
            ).resolve():
                raise ValueError("ambiguous whisper29 location")
            kind = "mlx" if device == "mps" else "cpu"
            run(p, kind, encoder(kind, weights()), Bank(), 3)
    for k in names(branch):
        if (cache / (k + ".npy")).is_file():
            continue
        print("v68", k, flush=True)
        if k.startswith(("v29_lang", "b29_lang")):
            from probe29 import apply
        elif k == "b29_condition":
            from train29 import apply
        elif k.startswith("b31_"):
            from train31 import apply
        elif k.startswith("b33_"):
            from train33 import apply
        elif k == "w39more_tracks":
            from train39 import apply
        else:
            run67.apply(p, k)
            continue
        apply(p, k)


def predict(file, branch, device, assets, v8, scratch=None, *, cover_tail=False):
    return run67.predict(
        file,
        branch,
        device,
        assets,
        v8,
        scratch,
        make=prepare,
        score=classify,
        cover_tail=cover_tail,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--branch", choices=["home", "voice"], default="home")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--v8", type=Path, default=ROOT.parent / "dog-teacher-v8")
    ap.add_argument("--scratch", type=Path)
    ap.add_argument(
        "--cover-tail",
        action="store_true",
        help="also score a final off-grid second at EOF when needed",
    )
    a = ap.parse_args()
    print(
        json.dumps(
            predict(
                a.file,
                a.branch,
                a.device,
                a.assets,
                a.v8,
                a.scratch,
                cover_tail=a.cover_tail,
            )
        )
    )
