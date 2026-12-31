"""Record acoustic data at 16 kHz and verify sample alignment for two reference layers."""

import zipfile
import io
from pathlib import Path
import hashlib
from collections import Counter
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from files19 import checked, RES
from cache11 import index, waves
from learning import save
from prepare11 import write_pcm
from events19 import sessions, read, compare


def inventory():
    nums = Counter()
    n_dogs = []
    checks = []
    rows = read()
    parts = sessions()
    with zipfile.ZipFile(checked("audio")) as z:
        entries = [
            k
            for k in z.namelist()
            if k.lower().endswith(".wav")
            and not k.startswith("__")
            and not Path(k).name.startswith(".")
        ]
        mapping = {Path(k).name: k for k in entries}
        if len(mapping) != len(entries) or set(mapping) != {a[0] for a in parts}:
            raise ValueError("audio list mismatch")
        for i, ((name, sub, secs), (stem, dog, first, second)) in enumerate(
            zip(parts, rows, strict=True)
        ):
            if name != stem or dog != sub:
                raise ValueError("unsorted data")
            k = mapping[name]
            if z.getinfo(k).file_size > 300 * 1024**2:
                raise ValueError("oversized input")
            raw = z.read(k)
            with sf.SoundFile(io.BytesIO(raw)) as f:
                sr = f.samplerate
                if sr != 48000 or f.channels not in (1, 2):
                    raise ValueError("unexpected audio format")
                nums[f"{sr}_{f.channels}_{f.subtype}"] += 1
                data = f.read(dtype="float32", always_2d=True)
            actual = len(data) / sr
            late = max(u[1] for u in first + second) - actual
            if abs(secs - actual) > 1.01 or late > 0.001:
                raise ValueError((i, secs, actual, late))
            audio = data.mean(1)
            x = resample_poly(audio, 1, 3).astype("f")
            if abs(len(x) / 16000 - actual) > 1 / 16000 or not np.isfinite(x).all():
                raise ValueError("resampling failure")
            checks.append(hashlib.sha256(x.tobytes()).hexdigest())
            n_dogs.append(sub)
            print(
                i,
                "secs",
                round(actual, 3),
                "max",
                round(float(abs(x).max()), 3),
                "end",
                round(late, 4),
                flush=True,
            )
            yield "play/recording%03d" % i, x
    if len(set(checks)) != len(parts) or len(set(n_dogs)) != 17:
        raise ValueError("duplicate recordings or missing dog")
    save(
        dict(
            sources=len(checks),
            subjects=len(set(n_dogs)),
            formats=dict(nums),
            recording_digest=hashlib.sha256("".join(checks).encode()).hexdigest(),
        ),
        RES / "inputs19.json",
    )


def build():
    write_pcm("play", inventory())
    files = index("play")["files"]
    if len(files) != 30:
        raise ValueError("missing sessions")
    sizes = [n for _, n, _, _ in files]
    if sizes != [len(w) for _, w in waves("play")]:
        raise ValueError("chunk coverage")
    compare(sizes)


if __name__ == "__main__":
    build()
