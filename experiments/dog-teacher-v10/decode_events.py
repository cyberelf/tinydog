"""All test-time candidate boundaries come from the waveform and learned activity."""

import argparse

import numpy as np
import torch
from events import STEP, SegmentNet, bounds, clips, merge, peaks, pool_matrix
from frames import CACHE, ROOT
from safetensors.torch import load_file

SEEDS = (101, 103, 107)


def weights(prefix, root=ROOT):
    return [root / "models" / f"{prefix}_{i}.safetensors" for i in SEEDS]


def models(prefix, root=ROOT):
    result = []
    for p in weights(prefix, root):
        m = SegmentNet()
        m.load_state_dict(load_file(p))
        result.append(m.eval())
    return result


def runs(v):
    return np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1, 2)


def from_frames(p, cut, minframes, gap, pad, duration, trigger=None):
    idx = runs(p >= cut)
    if not len(idx):
        return []
    ans = []
    for l, r in idx:
        if ans and l - ans[-1][1] <= gap:
            ans[-1][1] = int(r)
        else:
            ans.append([int(l), int(r)])
    return merge(
        [
            (
                max(0.0, round((l - pad) * STEP, 5)),
                min(duration, round((r + pad) * STEP, 5)),
            )
            for l, r in ans
            if r - l >= minframes and (trigger is None or p[l:r].max() >= trigger)
        ],
        0.0,
    )


def propose(c, frame):
    a = peaks(c)
    masks = sorted(set(a + merge(a, 0.10) + merge(a, 0.25)))
    # The low activity threshold covers weak, relatively steady calls even
    # when there is no distinct acoustic peak. No reference boundaries here.
    semantic = []
    for level, gap in ((-3.0, 3), (-1.25, 1), (0.0, 1), (1.0, 0)):
        semantic += from_frames(frame, level, 1, gap, 0, c.duration)
    chunks = set(masks + semantic)
    return sorted(chunks), set(masks)


@torch.inference_mode()
def evidence(c, nets):
    X = torch.from_numpy(c.x.astype("f"))[None]
    encoded = [net.encode(X, torch.ones(1, c.n, 1)) for net in nets]
    frame = torch.stack([v[1] for v in encoded]).mean(0)[0].numpy().astype("d")
    spans, energy = propose(c, frame)
    score = []
    for i in range(0, len(spans), 32):
        pool = torch.from_numpy(pool_matrix(spans[i : i + 32], c.n))[None]
        raw = [net.segments(encoded[j][0], pool) for j, net in enumerate(nets)]
        score += torch.stack(raw).mean(0)[0].tolist()
    # Average evidence on every covered frame. Long proposals do not cast
    # multiple votes at the same time step.
    val = np.zeros(c.n)
    total = np.zeros(c.n)
    ac = np.full(c.n, -12.0)
    mask = []
    for (s, e), z in zip(spans, score, strict=True):
        i, j = bounds((s, e), c.n)
        w = np.minimum(e, (np.arange(i, j) + 1) * STEP) - np.maximum(
            s, np.arange(i, j) * STEP
        )
        w = w.clip(0) / STEP
        val[i:j] += w * z
        total[i:j] += w
        if (s, e) in energy:
            ac[i:j] = np.maximum(ac[i:j], z)
            mask.append((s, e, z))
    seg = np.where(total > 0, val / total.clip(1e-8), -9.0)
    return np.column_stack((frame, seg, ac)), mask


def decode(logits, cfg, duration):
    t = cfg["kind"]
    if t == "acoustic":
        q = logits[:, 2]
    else:
        alpha = cfg["alpha"]
        q = alpha * logits[:, 1] + (1 - alpha) * logits[:, 0]
    return from_frames(
        q,
        cfg["cut"] - cfg.get("drop", 0.0),
        cfg["minframes"],
        cfg["gap"],
        cfg["pad"],
        duration,
        cfg["cut"],
    )


def process(part):
    prefix = "room" if part in ("cal", "fresh") else "strong"
    nets = models(prefix)
    names = []
    scores = []
    counts = []
    dur = []
    for c in clips(part):
        s, pk = evidence(c, nets)
        names.append(c.name)
        scores.append(s)
        counts.append(len(pk))
        dur.append(c.samples)
    assert np.isfinite(np.concatenate(scores)).all()
    np.savez(
        CACHE / part / "tracks.npz",
        logits=np.concatenate(scores),
        samples=dur,
        paths=names,
        peaks=counts,
        ns=[len(x) for x in scores],
    )
    print(part, len(names), "clips", sum(counts), "acoustic proposals", flush=True)


def tracks(part):
    z = np.load(CACHE / part / "tracks.npz")
    return list(
        zip(
            z["paths"].tolist(),
            z["samples"].tolist(),
            np.split(z["logits"], np.cumsum(z["ns"])[:-1]),
            strict=True,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["valid", "cal", "fresh", "test"])
    torch.set_num_threads(2)
    for arg in ap.parse_args().parts:
        process(arg)
