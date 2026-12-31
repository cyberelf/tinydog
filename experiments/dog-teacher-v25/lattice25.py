"""Binary conditional random field with exact, differentiable interval marginals.
Row i of a factor indexes the previous state. State 0 precedes each recording.
"""

import torch
from torch.nn import functional as F


def prefix(x):
    # Any positive per-matrix rescaling cancels out when computing marginals.
    k = 1
    length = x.shape[1]
    while k < length:
        y = x[:, :-k] @ x[:, k:]
        y = y / y.sum((-1, -2), keepdim=True).clamp_min(1e-20)
        x = torch.cat([x[:, :k], y], 1)
        k *= 2
    return x


def neighbors(x, backwards=False):
    if backwards:
        return torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


def windows(empty, stay, widths):
    # log P(all-zero segment) = log P(first zero) + sum log P(zero | prior zero)
    score = []
    for h in widths:
        if h == 1:
            base = empty
        else:
            after = F.pad(stay[:, 1:], (0, h - 1))
            base = empty + after.unfold(1, h - 1, 1).sum(-1)
        base = base.clamp(max=-1.0e-7)
        score.append(torch.log(-torch.expm1(base)) - base)
    return torch.stack(score, -1)


def factors(x, mask):
    activity, begin, end = x.unbind(-1)
    on = F.softplus(begin + 1.0)
    off = F.softplus(end + 1.0)
    logs = torch.stack([torch.zeros_like(activity), activity - on, -off, activity], -1)
    m = logs.clamp(-12, 9).exp().reshape(*activity.shape, 2, 2)
    eye = torch.eye(2, dtype=x.dtype, device=x.device)
    return torch.where(mask[:, :, None, None], m, eye)


def crf(x, mask, widths=(1, 5, 10)):
    m = factors(x, mask)
    forward = prefix(m)[:, :, 0, :]
    tail = prefix(m.flip(1).transpose(-1, -2)).transpose(-1, -2).flip(1).sum(-1)
    future = torch.cat([tail[:, 1:], torch.ones_like(tail[:, :1])], dim=1)
    mass = forward * future
    normal = mass.sum(-1).clamp_min(1.0e-18)
    no = (mass[..., 0] / normal).clamp(1.0e-9, 1.0)
    given = m * future[:, :, None, :]
    cond = given / given.sum(-1, keepdim=True).clamp_min(1.0e-18)
    stay = cond[:, :, 0, 0].clamp(1.0e-9, 1.0)
    transition = torch.stack([cond[:, :, 0, 1], cond[:, :, 1, 0]], -1)
    return windows(no.log(), stay.log(), widths), transition


def affine(s, b):
    # Associative scan over a_t*x+b_t, initialized with an inactive state.
    k = 1
    while k < s.shape[1]:
        v = b[:, k:] + s[:, k:] * b[:, :-k]
        u = s[:, k:] * s[:, :-k]
        s = torch.cat([s[:, :k], u], 1)
        b = torch.cat([b[:, :k], v], 1)
        k *= 2
    return b


def hazard(x, mask, widths=(1, 5, 10)):
    onset = torch.sigmoid(x[:, :, 0] - 3.0) * mask
    offset = torch.sigmoid(x[:, :, 1] - 1.0) * mask
    occ = affine(1.0 - onset - offset, onset)
    z = windows(
        (1.0 - occ).clamp(1.0e-9, 1.0).log(),
        (1.0 - onset).clamp(1.0e-9, 1.0).log(),
        widths,
    )
    return z, torch.stack([onset, offset], -1)
