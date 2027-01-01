"""Construct an audio-only blind listening panel from two training sources."""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from cache11 import CACHE, index, waves
from clean14 import unique_reviews, usable
from combine11 import primary
from fit12 import boundaries
from pseudo12 import EXPERTS

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOCAL = Path("local96")
ANSWERS = ROOT / "blind96.csv"
PANEL = LOCAL / "private.json"


def eligible(p):
    if p not in ("strong", "supplement"):
        raise ValueError("training only")
    lengths = np.array([r[1] for r in index(p)["files"]])
    g, s = boundaries(p)
    y = np.load(CACHE / p / "yam.npy")
    # Exclude salient music. Build no review labels from this detector.
    clean = np.maximum.reduceat(y[:, 132], s) < 0.035
    ok = usable(p, strict=True) & (lengths <= 160000) & (lengths >= 24000) & clean
    ids = np.flatnonzero(ok)
    if p == "supplement":
        ids = np.asarray(sorted(unique_reviews(ids)))
    return ids, g, s


def pick():
    rng = np.random.default_rng(9613)
    p = "supplement"
    ids, g, s = eligible(p)
    u = np.column_stack([primary(p, k) for k in EXPERTS]).clip(-6, 6)
    center = np.mean(u, 1)
    vote = (u >= 0).mean(1)
    mixed = (4 * vote * (1 - vote)) * (0.55 + 0.45 * np.tanh(u.std(1)))
    score = mixed + 0.15 * np.exp(-abs(center))
    maximum = np.maximum.reduceat(score, s)
    high = np.maximum.reduceat(center, s)
    # Prioritize recording disagreements, including clips with no confident positive.
    chosen = []
    manifest = index(p)["files"]
    seen = set()
    for mask, number in [(high < 1.6, 66), (high >= 1.6, 46)]:
        pool = ids[mask[ids]]
        for i in pool[np.argsort(-maximum[pool], kind="stable")]:
            channel = Path(manifest[i][0]).stem.split("+")[0]
            if channel in seen:
                continue
            chosen.append([p, int(i)])
            seen.add(channel)
            if len(seen) == (66 if number == 66 else 112):
                break
    if len(chosen) != 112:
        raise ValueError("too few channels")
    ids, _, s = eligible("strong")
    y = np.load(CACHE / "strong" / "yam.npy")
    peak = np.maximum.reduceat(y[:, 69], s)
    # A random control sample and a second, lower-confidence sample. Neither
    # selection consults annotations or the supervision index.
    a = rng.choice(ids, size=24, replace=False)
    rest = np.setdiff1d(ids, a)
    b = rng.choice(
        rest[(peak[rest] > 0.001) & (peak[rest] < 0.7)], size=24, replace=False
    )
    chosen.extend([["strong", int(i)] for i in np.r_[a, b]])
    rng.shuffle(chosen)
    return chosen


def render():
    LOCAL.mkdir(exist_ok=True)
    chosen = pick()
    panel = hashlib.sha256(json.dumps(chosen).encode()).hexdigest()
    if PANEL.exists() and json.loads(PANEL.read_text()) != chosen:
        raise ValueError("changed panel")
    PANEL.write_text(json.dumps(chosen))
    done = []
    for p in ("strong", "supplement"):
        dest = {i: j for j, (part, i) in enumerate(chosen) if part == p}
        for i, (_, w) in enumerate(waves(p)):
            if i not in dest:
                continue
            j = dest[i]
            peak = max(abs(w).max(), 0.01)
            if not np.isfinite(peak):
                raise ValueError("waveform")
            # No change to timing. Signals are replayed at 16 kHz, normalized solely for listening.
            sf.write(
                LOCAL / f"clip{j:03d}.wav", w * (0.82 / peak), 16000, subtype="PCM_16"
            )
            done.append(j)
    if sorted(done) != list(range(len(chosen))):
        raise ValueError("coverage")
    RES.mkdir(exist_ok=True)
    (RES / "panel96.json").write_text(
        json.dumps({"total": len(chosen), "digest": panel}, indent=2) + "\n"
    )
    print(len(chosen), panel, flush=True)


if __name__ == "__main__":
    render()
