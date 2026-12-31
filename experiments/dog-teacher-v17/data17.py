"""A common time grid for two distinct labeling policies. No waveform mixing across folds."""

import argparse
import time
import numpy as np
from cache11 import CACHE, index
from clean14 import usable
from cochlea14 import make
from learn13 import refs
from targets import wins
from tempo12 import inputs

ALLOWED = ("strong", "room", "animal", "extra", "background")


def make_features(p):
    path = CACHE / p / "views17.npy"
    if not path.is_file():
        tags, files, _ = inputs(p, ["tags"])
        aux = make(p)
        if tags.shape[1] != 252 or aux.shape != (len(tags), 304):
            raise ValueError((p, tags.shape, aux.shape))
        out = np.lib.format.open_memmap(
            path.with_suffix(".part.npy"), mode="w+", shape=(len(tags), 556), dtype="f2"
        )
        out[:, :252] = tags
        out[:, 252:] = aux
        out.flush()
        del out
        path.with_suffix(".part.npy").replace(path)
    z = np.load(path, mmap_mode="r")
    if z.shape != (index(p)["files"][-1][3], 556):
        raise ValueError("incomplete views")
    return z


def labels(p):
    if p not in ALLOWED:
        raise ValueError("training only")
    files = index(p)["files"]
    data = refs(p)
    path = CACHE / p / "labels17.npy"
    if path.is_file():
        return np.load(path, mmap_mode="r")
    out = np.zeros((files[-1][3], 2, 15), dtype="f2")
    for j, ((_, n, a, b), r) in enumerate(zip(files, data, strict=True)):
        count = 2 * (b - a)
        loc = np.arange(count)
        grid = out[a:b].reshape(count, 15)
        # Per-cell, .1 s, .5 s and 1 s labels, plus nuisance and call type heads.
        for k, (name, size) in enumerate(
            [
                ("broad", 1),
                ("broad", 5),
                ("broad", 25),
                ("broad", 50),
                ("speech", 25),
                ("cat", 25),
                ("bark", 25),
                ("rough", 25),
                ("pant", 25),
                ("original", 25),
            ]
        ):
            for l, t in r[name]:
                active = (loc / 50.0 < t) & ((loc + size) / 50.0 > l)
                grid[active, k] = 1.0
        for k, size in enumerate((1, 5, 25, 50)):
            grid[:, 10 + k] = (loc + size) * 320 <= n
            grid[0, 10 + k] = 1.0
        # A weak or underspecified event gets a separate generic target.
        grid[:, 14] = (grid[:, 2] > 0) & ~grid[:, 6:9].any(axis=1)
        y = wins(r["broad"], n)
        assert np.array_equal(grid[np.arange(len(y)) * 25, 3], y)
    if len(out) == 0:
        raise ValueError("empty split")
    np.save(path, out)
    return out


def windows(p):
    # 10s strips. Preserve 1s of real context on both sides of an interior crop.
    files = index(p)["files"]
    for i, (_, n, a, b) in enumerate(files):
        left = 0
        while left < b - a:
            size = min(250, b - a - left)
            stop = size if left + size >= b - a else 225
            first = 25 if left else 0
            yield i, a + left, size, first, stop
            if left + size >= b - a:
                break
            left += 200


def gather(parts):
    chunks = []
    for p in parts:
        make_features(p)
        labels(p)
        use = usable(p)
        r = refs(p)
        for i, start, length, left, right in windows(p):
            if use[i]:
                chunks.append(
                    (p, i, start, length, left, right, int(bool(r[i]["broad"])))
                )
    return chunks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    for part in ap.parse_args().parts:
        t = time.time()
        x = make_features(part)
        if part in ALLOWED:
            labels(part)
        print(
            part,
            x.shape,
            len(list(windows(part))),
            round(time.time() - t, 1),
            flush=True,
        )
