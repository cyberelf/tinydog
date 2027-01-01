"""Blind re-listening around a frozen alarm. Development only. No relabeling."""

from pathlib import Path
import json
import hashlib
import numpy as np
import soundfile as sf
from cache11 import waves
from rolling103 import DEV, SR
from score103 import development
from event102 import groups, alarms, pairing
from causal104 import TMP as OUT

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TMP = Path("local113")
PANEL = TMP / "mapping.json"
TYPES = ("false_empty", "miss", "correct", "background")
PRE = 0.8
POST = 1.6


def select(p, rng):
    d, prob, _ = development(p)
    tag, key = (
        ("first104", "voice_early_start")
        if p == "valid"
        else ("firsthome104", "room_early_start")
    )
    with np.load(OUT / f"{tag}_{p}.npz") as f:
        active = f[key]
    pool = {k: [] for k in TYPES}
    for i in np.flatnonzero(d.fold >= 0):
        ix = slice(d.starts[i], d.starts[i] + d.cnt[i])
        a = alarms(d.times[ix], active[ix])
        episodes = groups(d.truth[i])
        pairs = pairing(episodes, a)
        matched = {j for j, _, _ in pairs}
        length = d.n[i] / SR

        def add(kind, when):
            left = int(round((when - PRE) * SR))
            right = left + int(round((PRE + POST) * SR))
            use = (d.times[ix] > (left / SR)) & (d.times[ix] < (right / SR + 0.98))
            if not use.any() or float(prob[ix][use, 132].max()) > 0.08:
                return
            ref = any(max(l, left / SR) < min(r, right / SR) for l, r in d.truth[i])
            pool[kind].append(
                dict(p=p, i=int(i), start=left, stop=right, kind=kind, ref=ref)
            )

        if not episodes:
            if a:
                add("false_empty", max(0.0, a[0].heard - 0.25))
            else:
                add("background", float(rng.uniform(0.0, max(length - 0.35, 0.1))))
        else:
            for j, e in enumerate(episodes):
                add("correct" if j in matched else "miss", e[0][0])
    items = []
    seen = set()
    for label in TYPES:
        v = pool[label]
        rng.shuffle(v)
        target = 6
        for k in v:
            if k["i"] in seen:
                continue
            items.append(k)
            seen.add(k["i"])
            target -= 1
            if target == 0:
                break
        if target:
            raise ValueError(("short pool", p, label, len(v)))
    return items


def build():
    TMP.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(11307)
    selected = [r for p in DEV for r in select(p, rng)]
    rng.shuffle(selected)
    raw = json.dumps(selected, sort_keys=True)
    if PANEL.exists() and PANEL.read_text() != raw:
        raise ValueError("changed sample")
    PANEL.write_text(raw)
    hashes = []
    for p in DEV:
        which = {r["i"]: i for i, r in enumerate(selected) if r["p"] == p}
        for j, (_, wave) in enumerate(waves(p)):
            if j not in which:
                continue
            i = which[j]
            r = selected[i]
            a = r["start"]
            b = r["stop"]
            x = np.zeros(b - a, dtype="f")
            left = max(a, 0)
            right = min(len(wave), b)
            if right <= left:
                raise ValueError("empty clip")
            x[left - a : right - a] = wave[left:right]
            x *= 0.82 / max(float(abs(x).max()), 0.002)
            dest = TMP / f"clip{i:03d}.wav"
            sf.write(dest, x, SR, subtype="PCM_16")
            hashes.append((i, hashlib.sha256(dest.read_bytes()).hexdigest()))
    if len(hashes) != len(selected):
        raise ValueError("count")
    summary = dict(
        samples=len(selected),
        digest=hashlib.sha256(raw.encode()).hexdigest(),
        audio_digest=hashlib.sha256(json.dumps(sorted(hashes)).encode()).hexdigest(),
        samples_per_clip=38400,
    )
    print(summary)
    (RES / "panel113.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    build()
