"""Training-only supervision from the local frozen V98 multiscale audio encoders."""

import numpy as np
from prepare import CACHE, load
from prepare import WORK as T


def frame_targets(part):
    p = part.removesuffix("4000")
    if p not in {"room", "strong", "weak"}:
        raise ValueError(p)
    lab = np.load(T / f"{part}_labels.npz")
    lens = np.asarray([r[1] for r in load(CACHE / p / "manifest.json")["files"]])
    boundaries = np.r_[0, np.cumsum((lens + 639) // 640)]
    y = lab["ids"]
    origin = np.where(np.r_[True, y[:-1] != y[1:]], np.arange(len(y)), 0)
    offsets = (np.arange(len(y)) - np.maximum.accumulate(origin)) / 2 + (
        0.25 if part != p else 0
    )
    raw = np.load(CACHE.parent / "local98" / f"{p}.npy", mmap_mode="r")
    assert len(raw) == boundaries[-1]
    t = (offsets[:, None] + (np.arange(6) + 0.5) / 6) * 25
    idx = boundaries[y, None] + np.floor(t).astype(int)
    assert (idx < boundaries[y + 1, None]).all()
    z = raw[idx, :252].astype("f").clip(-6, 6)
    return z


def make(parts):
    assert tuple(parts[:2]) == ("strong", "room")
    data = [frame_targets(p) for p in parts]
    rng = np.random.default_rng(167)
    sample = np.concatenate(
        [z[rng.choice(len(z), 2400, replace=False)] for z in data[:2]]
    ).reshape(-1, 252)
    mu = sample.mean(0, dtype="d").astype("f")
    scales = sample.std(0, dtype="d").astype("f").clip(0.1)
    x = (sample - mu) / scales
    v, w = np.linalg.eigh(x.T @ x / len(x))
    a = w[:, ::-1][:, :32]
    rot = (a / (np.sqrt(np.maximum(v[::-1][:32], 0.02)) ** 0.55)) / scales[:, None]
    for p, z in zip(parts, data, strict=True):
        out = (z - mu) @ rot
        np.save(T / (p + "_teach.npy"), out.clip(-5, 5).astype("f"))
        print(p, out.shape, round(float(out.std()), 3), flush=True)


if __name__ == "__main__":
    make(["strong", "room", "weak", "strong4000", "room4000"])
