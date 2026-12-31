"""Check tag masks and the closed-form bag loss on short hypothetical recordings."""

import numpy as np
import torch
from bags26 import loss, supervision
from learning import save
from partial26 import RES, WEAK, data, outputs, partial


def verify():
    g, st, ok, labels = data()
    x = outputs()
    z, weight = partial(x, "soft")
    if (weight[~ok[g]] != 0.0).any():
        raise ValueError("excluded new clip")
    a, l, _, keep = supervision(WEAK)
    start = l.cumsum() - l
    i = start[g] + 5 * (np.arange(len(g)) - st[g])
    if (
        not np.array_equal(a[i, 7], labels[g])
        or not np.array_equal(a[i, 5], weight)
        or not np.array_equal(a[i, 2], z)
        or not np.array_equal(keep, ok)
    ):
        raise ValueError("target assignment")
    low = ok & labels & (np.maximum.reduceat(x.mean(1), st) < 0)
    nr = int((ok & labels & (np.add.reduceat(weight, st) == 0.0)).sum())
    # Two instances and one masked, deliberately large target.
    vals = torch.tensor([-0.75, 1.75, 17.0], dtype=torch.float64)
    gold = torch.zeros((1, 3, 8), dtype=torch.float64)
    gold[:, :2, 6] = 1.0
    mask = torch.tensor([[True, True, False]])
    seq = vals[None, :, None].expand(1, 3, 3).clone().requires_grad_()
    target = 0.44 * torch.log(torch.exp(vals[:2] / 0.44).mean()) + 0.64
    observed = []
    for truth in [0, 1]:
        gold[:, :, 7] = truth
        result = loss(seq, gold, torch.ones(1), mask, (1.0, 0.0))
        grad = torch.autograd.grad(result, seq)[0]
        ref = (torch.nn.functional.softplus(target) - truth * target) * (
            0.70 + 0.30 * truth
        )
        observed.append(abs(float((result - ref).detach())))
        if (
            not (grad[0, :2, 2] * (1 - 2 * truth) > 0.0).all()
            or grad[0, 2, 2] != 0.0
            or grad[:, :, :2].abs().sum() != 0.0
        ):
            raise ValueError("gradient mask")
    if max(observed) > 1.0e-12:
        raise ValueError("pooling")
    out = {
        "nontriggering_positive_bags": int(low.sum()),
        "positive_bags_without_timing": nr,
        "masked_files": int((~ok).sum()),
        "max_bag_difference": max(observed),
    }
    save(out, RES / "proof26.json")
    print(out)


if __name__ == "__main__":
    verify()
