"""Check exact marginal likelihood, overlap handling, gradients and padding."""

import torch
from subnet31 import MODES, Network, cost


def main():
    torch.manual_seed(3109)
    torch.set_num_threads(2)
    for k in (2, 4):
        m = torch.arange(18)[None, :] < torch.tensor([18, 7, 1])[:, None]
        s = (torch.rand(3, 18, 3, k) > 0.78).float()
        s[0, 0, 0, :] = 1
        y = torch.cat([s.amax(-1), torch.ones(3, 18, 3), s.flatten(2)], -1)
        y[:, 3, 3:6] = 0.0
        x = torch.randn(3, 18, 17)
        for kind in MODES:
            net = Network(17, kind, k, h=12).eval()
            r = net(x, m)
            t = net(torch.where(m[:, :, None], x, 10000.0), m)
            torch.testing.assert_close(r[0][m], t[0][m])
            if kind == "split":
                p = torch.cat([torch.zeros_like(r[1][:, :, :, :1]), r[1]], -1).softmax(
                    -1
                )
                torch.testing.assert_close(r[0].sigmoid(), p[:, :, :, 1:].sum(-1))
            r[1].retain_grad()
            r[2].retain_grad()
            loss = cost(net, r, y, m, torch.ones(3), torch.ones(k))
            loss.backward()
            for z in r[1:]:
                if z.grad is None:
                    continue
                if not torch.isfinite(z.grad).all():
                    raise ValueError("unstable gradient")
                if z.grad[~m].abs().sum() > 0 or z.grad[:, 3].abs().sum() > 0:
                    raise ValueError("invalid window participates")
            if not torch.isfinite(loss) or not (
                net.load[0].weight.grad.abs().sum() > 0
            ):
                raise ValueError("loss")
    print("passed: 12 modes, overlap, marginal probabilities, gradients and padding")


if __name__ == "__main__":
    main()
