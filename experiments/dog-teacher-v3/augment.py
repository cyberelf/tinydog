"""Mix real training speech with barks at differing levels. Mix isolated cat sounds separately."""

import io
import zipfile

import numpy as np

from blind import signal
from data import load, write
from newdata import dst
from prior import names
from scene import Writer


def continuous(stems, n):
    return np.where(stems[: -n + 1] == stems[n - 1 :])[0]


def join(a, i, n):
    return np.r_[a[i], a[i + 1 : i + n, 8000:].reshape(-1)]


def labels(a, i, n):
    return np.concatenate([a[i]] + [v[:, 50:] for v in a[i + 1 : i + n]], axis=1)


def active(x):
    return max(1.0e-6, np.percentile(np.sqrt(np.mean(x.reshape(-1, 400) ** 2, 1)), 95))


def mix(a, b, db):
    v = a * (10 ** (db / 20) / active(a)) + b / active(b)
    return (v * (0.84 / max(abs(v).max(), 1.0e-5))).astype("f")


def main():
    rng = np.random.default_rng(3604)
    room = np.array(load("room", "pcm"))
    train = np.array(load("train", "pcm"))
    assert np.isfinite(room).all() and np.isfinite(train).all()
    rt = load("room", "tags")
    rp = load("room", "paths")
    tt = np.zeros((len(train), 3, 100), np.uint8)
    tt[:, 0] = load("train", "time")
    dogs = continuous(names("train"), 5)
    dogs = [
        i
        for i in dogs
        if labels(tt, i, 5)[0].sum() >= 30 and active(join(train, i, 5)) > 1e-4
    ]
    speech = []
    ambient = []
    for i in continuous(rp, 5):
        y = labels(rt, i, 5)
        if y[:2].any():
            continue
        if active(join(room, i, 5)) < 0.0001:
            continue
        ambient.append(i)
        if y[2].sum() >= 140:
            speech.append(i)
    assert len(speech) > 100 and len(dogs) > 100
    report = []
    dst_mix = Writer("mix")
    for j, i in enumerate(rng.choice(dogs, 1000, replace=len(dogs) < 1000)):
        k = rng.choice(speech)
        s = float(rng.choice([-9, -6, -3, 0, 3, 6, 9]))
        y = np.maximum(labels(tt, i, 5), labels(rt, k, 5))
        x = mix(join(train, i, 5), join(room, k, 5), s)
        dest = f"mix{j:04d}"
        report.append(
            {"key": dest, "dog_window": int(i), "background": int(k), "relative_db": s}
        )
        dst_mix.add(dest, x, truth=y)
    dst_mix.finish()
    cats = Writer("cats")
    with zipfile.ZipFile(dst("cat")) as archive:
        files = sorted(p for p in archive.namelist() if p.lower().endswith(".wav"))
        assert len(files) == 440
        for j, p in enumerate(files):
            v = signal(io.BytesIO(archive.read(p)))
            if len(v) > 48000:
                start = (len(v) - 48000) // 2
                v = v[start : start + 48000]
            pos = int(rng.integers(48001 - len(v)))
            v = np.pad(v, (pos, 48000 - pos - len(v)))
            k = rng.choice(ambient)
            y = labels(rt, k, 5)
            # The auxiliary cat label is only a proxy for the active part of the source.
            rms = np.sqrt((v.reshape(300, 160) ** 2).mean(1))
            assert rms.max() > 0
            y[1] = np.convolve(rms > rms.max() * 0.05, np.ones(7), "same") > 0
            s = float(rng.choice([-3, 0, 3, 6, 9, 12, 18]))
            x = mix(v, join(room, k, 5), s)
            dest = f"cat{j:04d}"
            report.append(
                {
                    "key": dest,
                    "cat_source": p,
                    "background": int(k),
                    "relative_db": s,
                    "offset": pos,
                }
            )
            cats.add(dest, x, truth=y)
    cats.finish()
    write("mixtures.json", report)


if __name__ == "__main__":
    main()
