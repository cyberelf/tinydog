"""Use the learned mask and local energy valleys for boundaries, then score entire proposals."""

import torch
from decode_events import from_frames
from events import bounds, pool_matrix
from scipy.ndimage import maximum_filter1d


def candidates(c, frame, cfg):
    db = c.energy.reshape(c.n, 4).mean(1)
    valley = (maximum_filter1d(db, 11) - db - 6.0).clip(0) / 6.0
    activity = frame - cfg["valley"] * valley
    return from_frames(
        activity, cfg["edge"], cfg["minframes"], cfg["gap"], 0, c.duration
    )


@torch.inference_mode()
def score_clip(c, nets, configs):
    x = torch.from_numpy(c.x.astype("f"))[None]
    states = [net.encode(x, torch.ones(1, c.n, 1)) for net in nets]
    frame = torch.stack([v[1] for v in states]).mean(0)[0].numpy().astype("d")
    proposals = [candidates(c, frame, cfg) for cfg in configs]
    spans = sorted({iv for s in proposals for iv in s})
    scores = {}
    for i in range(0, len(spans), 32):
        selection = spans[i : i + 32]
        pool = torch.from_numpy(pool_matrix(selection, c.n))[None]
        raw = [net.segments(h, pool) for (h, _), net in zip(states, nets, strict=True)]
        whole = torch.stack(raw).mean(0)[0].tolist()
        for iv, s in zip(selection, whole, strict=True):
            q = frame[slice(*bounds(iv, c.n))]
            scores[iv] = (s, float(0.6 * q.mean() + 0.4 * q.max()))
    return [[(iv, *scores[iv]) for iv in proposal] for proposal in proposals]


def strength(s, f, mix):
    return s * mix + f * (1.0 - mix)


def detect(c, nets, cfg):
    scored = score_clip(c, nets, [cfg])[0]
    return [iv for iv, s, f in scored if strength(s, f, cfg["mix"]) >= cfg["cut"]]
