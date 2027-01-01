"""Check every subframe target, padding independence, and exact training/evaluation stride."""

import numpy as np
import torch
from dataset97 import labels, n_windows, targets
from encode93 import layout93
from grid97 import TRAIN
from learn13 import truth
from project97 import locations

from local97 import Timeline, error


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(9707)
    net = Timeline(49).eval()
    ns = torch.tensor([1, 15980, 16000, 16083, 24000, 24001, 170917])
    x = torch.randn(len(ns), 270, 49)
    y = torch.randint(0, 2, (len(ns), 540, 5)).float()
    with torch.no_grad():
        output = net(x, ns)
        biggest = 0.0
        for i, n in enumerate(ns):
            f = max(25, int((n + 639) // 640))
            q = net(x[i : i + 1, :f], ns[i : i + 1])
            for j, (a, b) in enumerate(zip(output, q, strict=True)):
                if j == 1:
                    diff = (a[i] - b[0]).abs()
                else:
                    bound = int((n + 319) // 320 if j == 0 else n_windows(n.numpy(), 5))
                    diff = (a[i, :bound] - b[0, :bound]).abs().max()
                biggest = max(biggest, diff.item())
        if biggest > 1e-4:
            raise ValueError("padding")
        print("maximum batch difference", biggest)
    net.train()
    for mode in ["basic", "contrast", "boundaries"]:
        net.zero_grad()
        loss = error(net(x, ns), ns, y, mode)
        loss.backward()
        if not torch.isfinite(loss) or not all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
        ):
            raise ValueError("gradient")
        print(mode, loss.item())
    for p in TRAIN:
        full = targets(p)
        n, f, h = layout93(p)
        a, b, w = locations(f, h)
        if not (
            len(a) == f[-1] and (b >= a).all() and (w >= 0).all() and (w <= 1).all()
        ):
            raise ValueError("mapping")
        out = []
        for i in range(0, len(n), 40):
            v = n[i : i + 40]
            bound = 2 * max(25, max(np.diff(f)[i : i + len(v)]))
            yy = torch.full((len(v), bound, 5), -1.0)
            for j in range(len(v)):
                src = torch.from_numpy(full[2 * f[i + j] : 2 * f[i + j + 1]])
                yy[j, : len(src)] = src
            valid, local, dense, active, bag = labels(torch.from_numpy(v), yy)
            order = active[:, ::5]
            if not np.array_equal(order.sum(1).numpy(), n_windows(v)):
                raise ValueError("layout")
            out.extend(dense[:, ::5][order].numpy())
        if not np.array_equal(out, truth(p)):
            raise ValueError("temporal mapping")
        print("raw training grid", p, len(out), flush=True)


if __name__ == "__main__":
    verify()
