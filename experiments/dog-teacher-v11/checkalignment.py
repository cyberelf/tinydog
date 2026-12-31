"""Estimate source-timing consistency on training-only duplicates, never add them to a split."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path
from random import Random

import numpy as np
import soundfile as sf
from animaldata import CAT, DOG, LOCAL, decode, get, tune
from scipy.signal import correlate, resample_poly


def sync(x, y):
    x = x - x.mean()
    y = y - y.mean()
    c = correlate(x, y, mode="full", method="fft") / np.sqrt((x @ x) * (y @ y) + 1e-12)
    k = int(np.argmax(abs(c)))
    return float(abs(c[k])), (k - len(y) + 1) / 16000


def sample(n=18):
    pool = []
    folder = Path("cache10/room")
    f = json.loads((folder / "manifest.json").read_text())
    who = {r[0][1:12]: i for i, r in enumerate(f["files"])}
    assert len(who) == len(f["chunks"])
    for p in sorted(LOCAL.glob("shard_*.json")):
        k = int(p.stem.split("_")[1])
        for s, r in json.loads(p.read_text()).items():
            if s not in who or any(tune(t) for t in r["human"]):
                continue
            if not any(t["event_name"] in DOG | CAT for t in r["events"]):
                continue
            if r["page"]["typ"] == "plain":
                pool.append((who[s], k, r["page"]))
    Random(119).shuffle(pool)
    audio = np.memmap(folder / "pcm.bin", mode="r", dtype="f").reshape(-1, 160000)

    def one(t):
        ix, k, p = t
        samples = decode(get(k, p["left"], p["right"]), p["typ"])
        wav, sr = sf.read(io.BytesIO(samples[p["id"]]), dtype="float32", always_2d=True)
        q = gcd(16000, sr)
        alt = resample_poly(wav.mean(1), 16000 // q, sr // q)
        raw = np.array(audio[ix, : f["files"][ix][1]])
        peak, lag = sync(raw, alt)
        return [peak, lag, len(raw) / 16000, len(alt) / 16000]

    with ThreadPoolExecutor(3) as pooler:
        out = list(pooler.map(one, pool[:n]))
    x = np.array(out)
    return dict(
        training_only=True,
        n=len(x),
        correlation_median=float(np.median(x[:, 0])),
        aligned_40ms=int(((x[:, 0] > 0.3) & (abs(x[:, 1]) < 0.04)).sum()),
        aligned_100ms=int(((x[:, 0] > 0.3) & (abs(x[:, 1]) < 0.1)).sum()),
        pairs=out,
    )


if __name__ == "__main__":
    z = sample()
    print({k: v for k, v in z.items() if k != "pairs"})
    print(np.round(z["pairs"], 4))
    (Path(__file__).resolve().parent / "results" / "animal_alignment.json").write_text(
        json.dumps(z, indent=2) + "\n"
    )
