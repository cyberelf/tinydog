"""Rebuild the V14 and V20 detectors from audio without annotations or source IDs."""

import argparse
import contextlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
if (ROOT.parent / "dog-teacher-v13").is_dir():
    sys.path[1:1] = [
        str(ROOT.parent / f"dog-teacher-v{i}") for i in (*range(20, 10, -1), 8, 6, 10)
    ]


def rules(branch):
    import metric20

    import domain14

    if branch == "home":
        d = json.loads((domain14.RES / "minimal14.json").read_text())
        return [d["rules"][d["primary"]]["rule"]]
    if branch != "voice":
        raise ValueError("unknown target")
    d = json.loads((metric20.RES / "metricvoice20.json").read_text())[
        "speech_conditional_soft_confirmed"
    ]
    if d["style"] != "confirmed":
        raise ValueError("style")
    return [d[k] for k in ("rule", "alternate")]


def names(branch):
    return sorted(
        {k.removeprefix("max/") for r in rules(branch) for k in r["local"] + r["scene"]}
    )


def classify(p, branch):
    import numpy as np
    from factor13 import infer
    from fit12 import boundaries
    from switch18 import styles
    from voicegate13 import score

    g, st = boundaries(p)
    if branch == "home":
        z = infer(p, rules(branch)[0])
    else:
        direct, repeat = [score(p, c) for c in rules(branch)]
        z = styles(direct, repeat, g, st)["confirmed"]
    if z.shape != g.shape or not np.isfinite(z).all():
        raise ValueError("scores")
    return z


def acoustic(p, branch, assets, v8, device):
    from cache11 import CACHE
    from run12 import acoustic as base
    from run13 import audio

    members = names(branch)
    original = [
        k
        for k in members
        if not k.startswith(
            ("v13_", "tag13_", "a13_", "b14_", "s14_", "w14_", "b18_", "v20_")
        )
    ]
    base(p, original, assets, v8, device)
    if not (CACHE / p / "ced_time.npy").is_file():
        from ced11 import CED, extract

        extract(CED(assets, device), p, ["time"])
    audio(p, {"eat13_scene", "aves13_scene"}, assets, device)
    if branch == "voice":
        from data17 import make_features
        from penult13 import ensure
        from repeat18 import compute
        from speech14 import Frozen, generate

        make_features(p)
        compute(p)
        ensure([p], "atst", device)
        if not (CACHE / p / "wavlm14.bin").is_file():
            generate(p, Frozen(assets, device), 5)
        if not (CACHE / p / "hidden16.npy").is_file():
            import mlx.core as mx
            from hidden16 import make
            from omni16 import A, Thinker

            mx.set_cache_limit(260 * 1024**2)
            net = Thinker(assets / "omni16")
            net.w = {k: v for k, v in net.w.items() if k.startswith(A)}
            make(p, net)


def apply(p, k):
    if k.startswith(("s14_", "w14_")):
        from learner14 import apply as tree

        tree(p, k)
    elif k.startswith("b14_"):
        from compose14 import apply as deep

        deep(p, k, "cpu")
    elif k == "b18_chain":
        from fit18 import apply as repeat

        repeat(p, k)
    elif k.startswith("v20_"):
        from metric20 import apply as kernel

        kernel(p, k, k[4:])
    else:
        from run13 import apply as original

        original(p, k, "cpu")


def prepare(p, branch, assets, v8, device):
    from cache11 import CACHE

    acoustic(p, branch, assets, v8, device)
    for k in names(branch):
        if not (CACHE / p / (k + ".npy")).is_file():
            print("head", k, flush=True)
            apply(p, k)


def predict(
    path,
    branch,
    device,
    assets,
    v8,
    scratch=None,
    *,
    make=prepare,
    score=classify,
    cover_tail=False,
):
    import torch
    from audio4 import signal
    from prepare11 import write_pcm
    from tail67 import manifest, output

    torch.set_num_threads(2)
    a = signal(Path(path).resolve())
    if not len(a):
        raise ValueError("empty audio")
    assets, v8 = Path(assets).resolve(), Path(v8).resolve()
    with (
        tempfile.TemporaryDirectory(prefix="tinydog67-", dir=scratch) as d,
        contextlib.chdir(d),
        contextlib.redirect_stdout(sys.stderr),
    ):
        write_pcm("input", manifest(a, cover_tail))
        make("input", branch, assets, v8, device)
        z = score("input", branch)
    return output(len(a), z, cover_tail)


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
