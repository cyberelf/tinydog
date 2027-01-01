"""Jointly learn clip presence, signed one-second decisions and competing sources."""

import numpy as np
import torch
import torch.nn.functional as F
from inputs92 import PART, TASKS, TRAIN
from torch import nn


def normal(x):
    mean = x.mean(0, dtype="d").astype("f")
    var = np.zeros(len(mean), "d")
    for start in range(0, len(x), 2048):
        d = x[start : start + 2048] - mean
        var += (d * d).sum(0, dtype="d")
    std = np.sqrt(var / len(x)).clip(1e-4).astype("f")
    return mean, std


def forward_shift(a, valid, offset):
    b = torch.roll(a, offset, 1)
    use = torch.roll(valid, offset, 1)
    if offset > 0:
        use[:, :offset] = False
    else:
        use[:, offset:] = False
    return torch.where(use[..., None], b, a)


class Network(nn.Module):
    def __init__(self, d, common=True, h=96):
        super().__init__()
        self.common = common
        self.frame = nn.Sequential(
            nn.Dropout(0.16),
            nn.Linear(d, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
        )
        self.mix = nn.Sequential(
            nn.Linear(4 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(h, h),
        )
        self.head = nn.Linear(h, len(TASKS))
        self.attn = nn.Linear(h, len(TASKS))
        self.interval = nn.Sequential(
            nn.Linear(3 * h, h),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(h, 1 if common else 2),
        )
        self.pooled = nn.Sequential(
            nn.Linear(2 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(h, len(TASKS)),
        )

    def forward(self, x, valid):
        # No cross-file normalisation. Ignore every padding position in sequence operations.
        x = x.masked_fill(~valid[..., None], 0.0)
        z = self.frame(x)
        left = forward_shift(z, valid, 1)
        right = forward_shift(z, valid, -1)
        z = z + self.mix(
            torch.cat(
                (
                    z,
                    torch.maximum(left, right) - z,
                    torch.minimum(left, right) - z,
                    abs(left - right),
                ),
                -1,
            )
        )
        mean = (z * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        peak = z.masked_fill(~valid[..., None], -1.0e4).amax(1)
        shared = self.head(z)
        u = torch.cat(
            [z, mean[:, None, :].expand_as(z), peak[:, None, :].expand_as(z)], -1
        )
        specialist = self.interval(u)
        primary = shared[:, :, :1] + specialist
        evidence = torch.cat((primary.mean(-1, keepdim=True), shared[:, :, 1:]), -1)
        attention = (
            (self.attn(z) + 0.7 * evidence)
            .masked_fill(~valid[..., None], -1.0e4)
            .softmax(1)
        )
        score = (attention * evidence).sum(1)
        pooled = self.pooled(torch.cat((mean, peak), 1))
        return primary, shared, score, pooled


def batches(n, batch, rng=None):
    # Similar lengths share a matrix. Only update the clip order within an epoch.
    a = np.arange(len(n))
    if rng is not None:
        rng.shuffle(a)
    groups = []
    for z in range(0, len(a), batch * 9):
        b = a[z : z + batch * 9]
        b = b[np.argsort(n[b], kind="stable")]
        for i in range(0, len(b), batch):
            groups.append(b[i : i + batch])
    if rng is not None:
        rng.shuffle(groups)
    return groups


def pack(data, ids, mean, std, training=False, extra=0):
    n = data.n[ids]
    j = np.arange(int(n.max()) + extra)
    active = j[None, :] < n[:, None]
    idx = data.start[ids, None] + np.minimum(j[None, :], n[:, None] - 1)
    x = ((data.x[idx] - mean) / std).clip(-6.0, 6.0)
    x[~active] = 40 if extra else 0
    values = (torch.from_numpy(x), torch.from_numpy(active))
    if not training:
        return values
    return (
        *values,
        torch.from_numpy(data.y[idx]),
        torch.from_numpy(data.cls[ids]),
        torch.from_numpy(data.w[ids]),
        torch.from_numpy(data.domain[ids]),
    )


def binary(logit, target):
    return F.binary_cross_entropy_with_logits(
        logit, target.clamp_min(0), reduction="none"
    ) * (target >= 0)


def train_loss(net, batch, options):
    x, m, y, c, w, domain = batch
    logits, sub, att, clip = net(x, m)
    voice = domain == TRAIN.index("strong")
    weak = domain == TRAIN.index(PART)
    which = voice.long() if not net.common else torch.zeros_like(domain)
    main = logits.gather(2, which[:, None, None].expand(-1, m.size(1), 1)).squeeze(-1)
    primary = (binary(main, y[:, :, 0]) * m).sum(1) / m.sum(1)
    pooled_loss = 0.68 * binary(att, c) + 0.32 * binary(clip, c)
    f = pooled_loss[:, 0]
    # Known derivatives are auxiliary supervision. Missing subtype annotations have zero weight.
    aux = (binary(sub, y) * m[..., None]).sum((1, 2)) / (
        1 + ((y >= 0) & m[..., None]).sum((1, 2))
    )
    conf = pooled_loss[:, 1:].sum(1) / (1 + (c[:, 1:] >= 0).sum(1))
    supervised = torch.where(weak, 0.86, 0.34)
    loss = (primary + supervised * f + 0.34 * aux + 0.22 * conf) * w
    if options.get("hard", False):
        uncertain = (torch.sigmoid(main) - y[:, :, 0].clamp_min(0)).abs()
        hard = (binary(main, y[:, :, 0]) * m * uncertain.detach()).amax(1)
        loss += 0.22 * w * hard
    return loss.mean()


def parity(net, data, mean, std):
    net.eval()
    i = int(np.argmin(data.n))
    j = int(np.argmax(data.n))
    with torch.no_grad():
        main = net(*pack(data, [i], mean, std))
        other = net(*pack(data, [i, j], mean, std, extra=5))
    err = 0.0
    for a, b in zip(main, other, strict=True):
        z = b[:1, : a.size(1)]
        err = max(err, float(torch.max(abs(a - z))))
    if err > 1.0e-4:
        raise ValueError("batch coupling")
    return err


@torch.no_grad()
def predict(net, data, mean, std, voice=False):
    net.eval()
    out = np.zeros((len(data.x), 4), "f")
    clip = np.zeros((len(data.n), 3), "f")
    done = np.zeros(len(data.n), int)
    j = int(voice and not net.common)
    for ids in batches(data.n, 48):
        x, m = pack(data, ids, mean, std)
        a, b, c, d = net(x, m)
        for t, i in enumerate(ids):
            sl = slice(data.start[i], data.start[i] + data.n[i])
            v = int(data.n[i])
            out[sl, 0] = a[t, :v, j].numpy()
            out[sl, 1:] = b[t, :v, :3].numpy()
        clip[ids, 0] = c[:, 0].numpy()
        clip[ids, 1] = d[:, 0].numpy()
        clip[ids, 2] = c[:, 1].numpy()
        done[ids] += 1
    if (
        not (done == 1).all()
        or not np.isfinite(out).all()
        or not np.isfinite(clip).all()
    ):
        raise ValueError("coverage")
    return out, clip
