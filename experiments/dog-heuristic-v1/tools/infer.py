"""Score an audio file through the published C detector. Requires an ordinary host C compiler."""

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
from audio4 import HOP, ROOT, SR, loadjson, signal
from freeze import library, stream


def run(audio, tag, home=False, block=False):
    meta = loadjson(ROOT / "selection.json")["programs"][tag]
    feed = (ROOT / "stream" / tag).is_dir() and not block
    source = ROOT / ("stream" if feed else "generated") / tag
    signal16 = signal(audio)
    if len(signal16) < SR:
        signal16 = np.pad(signal16, (0, SR - len(signal16)))
    n = len(signal16) // HOP
    pcm = (
        np.clip(np.rint(signal16[: n * HOP] * 32768), -32768, 32767)
        .astype("i2")
        .reshape(n, HOP)
    )
    with tempfile.TemporaryDirectory(prefix="dogfile.") as stage:
        lib = library(source, str(Path(stage) / "detector"), feed)
        z, bit = stream(
            lib,
            pcm,
            {"right": np.arange(1, n, dtype="i"), "offsets": np.arange(n - 1) * HOP},
        )
    cut = meta["home_threshold" if home else "threshold"]
    assert np.array_equal(bit, z >= meta["threshold"])
    return z, cut


if __name__ == "__main__":
    cfg = loadjson(ROOT / "selection.json")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio", type=Path)
    cli.add_argument("--tier", choices=list(cfg["programs"]), default=cfg["primary"])
    cli.add_argument(
        "--home", action="store_true", help="use the stricter DCASE training threshold"
    )
    cli.add_argument(
        "--block",
        action="store_true",
        help="use 500 ms implementation even when the 20 ms version is available",
    )
    a = cli.parse_args()
    z, cut = run(a.audio, a.tier, a.home, a.block)
    wr = csv.writer(sys.stdout, lineterminator="\n")
    wr.writerow(["start_s", "end_s", "score", "threshold", "dog"])
    for i, v in enumerate(z):
        wr.writerow([i / 2, i / 2 + 1, int(v), cut, int(v >= cut)])
