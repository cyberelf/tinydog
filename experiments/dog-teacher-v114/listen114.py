"""Small listening audit. Output only to the private working directory."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from cache11 import waves
from pool71 import labels
from targets import wins

from fetch114 import pools
from measures114 import CUTS
from score114 import join, load_raw


def candidates():
    # This exploratory panel was drawn before adding the background cohort.
    # Replay that original sampling frame, not the final performance denominator.
    dropped = set()
    for left, right in (
        ("event", "event"),
        ("animals", "event"),
        ("event", "play"),
        ("event", "valid"),
        ("event", "strong"),
    ):
        links = json.loads(Path(f"link-{left}-{right}.json").read_text())
        for a, b in links["matches"]:
            if left == "event":
                dropped.add(a)
            if right == "event":
                dropped.add(b)
    clips = join("event", load_raw("event")[0], [])
    p, m = labels()
    types = defaultdict(list)
    for i, (k, c) in enumerate(zip(pools()["event"], clips, strict=True)):
        if i in dropped:
            continue
        spans = c.events["poly"]
        pos = wins(spans, c.samples)
        brief = wins([(a, b) for a, b in spans if b - a <= 5], c.samples)
        long = pos & ~wins([(a, b) for a, b in spans if b - a <= 10], c.samples)
        alarm = c.peak >= CUTS["development"]
        t = 0.5 * np.arange(len(pos))
        valid = (t >= 1) & (t + 2 <= c.samples / 16000)
        for name, a, b in p[k] + m[k]:
            if name in ("Music", "Voices"):
                valid &= (t - 1 >= b) | (t + 2 <= a)
        for case, mask in [
            ("short_miss", brief & ~alarm),
            ("long_miss", long & ~alarm),
            ("extra", ~pos & alarm),
            ("hit", pos & alarm),
        ]:
            for j in np.flatnonzero(valid & mask):
                types[case].append((i, int(j), case))
    return types


def make():
    rng = np.random.default_rng(11427)
    bank = candidates()
    picks = []
    for case in sorted(bank, key=lambda k: (len({q[0] for q in bank[k]}), k)):
        rng.shuffle(bank[case])
        count = 0
        for x in bank[case]:
            if any(i == x[0] for i, _, _ in picks):
                continue
            picks.append(x)
            count += 1
            if count == 4:
                break
        if count != 4:
            raise ValueError("not enough distinct recordings")
    rng.shuffle(picks)
    dst = Path("listen114")
    dst.mkdir(exist_ok=True)
    for i, (_, w) in enumerate(waves("event")):
        for j, (idx, t, _) in enumerate(picks):
            if i == idx:
                x = w[8000 * t - 16000 : 8000 * t + 32000]
                if len(x) != 48000:
                    raise ValueError("partial context")
                x = x * (0.85 / max(1e-6, np.max(np.abs(x))))
                sf.write(dst / f"{j:02d}.wav", x, 16000, subtype="PCM_16")
    (dst / "key.json").write_text(json.dumps(picks))
    removed = json.loads(Path("screen114.json").read_text())["removed"]["event"]
    print(
        "Panel rows outside final scoring set:",
        [i for i, (k, _, _) in enumerate(picks) if k in removed],
    )


if __name__ == "__main__":
    make()
