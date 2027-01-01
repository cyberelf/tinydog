"""Does auxiliary recognition improve the localized dog prediction?
The file and training partition are never inputs to the acoustic network.
"""

import torch
from data53 import COLS, N_AUX
from torch import nn
from torch.nn import functional as F

MODES = ["base", "canine", "environment", "joint", "feedback", "transfer", "separate"]
MIXED = {"transfer", "separate"}


def local(h, m, d):
    x = h * m[..., None]
    fill = torch.zeros_like(x[:, :d])
    return torch.cat(
        [torch.cat([fill, x[:, :-d]], 1), x, torch.cat([x[:, d:], fill], 1)], 2
    )


def pool(x, mask):
    """Feature max/average inside a 1 s span. Stride 500 ms."""
    b, _n, d = x.shape
    z = x.masked_fill(~mask[..., None], -1e4).reshape(b, 20, 5, d).amax(2)
    high = torch.maximum(z[:, :-1], z[:, 1:])
    a = (x * mask[..., None]).reshape(b, 20, 5, d).sum(2)
    c = mask.reshape(b, 20, 5, 1).sum(2)
    count = c[:, :-1] + c[:, 1:]
    avg = (a[:, :-1] + a[:, 1:]) / count.clamp_min(1)
    return high.masked_fill(count == 0, 0), avg


class Branch(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.projection = nn.Sequential(
            nn.Linear(COLS, 72), nn.LayerNorm(72), nn.GELU()
        )
        self.drop = nn.Dropout1d(0.16)
        self.cells = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(216, 72),
                    nn.LayerNorm(72),
                    nn.GELU(),
                    nn.Dropout(0.13),
                    nn.Linear(72, 72),
                )
                for _ in range(3)
            ]
        )
        self.norm = nn.LayerNorm(72)
        self.detail = nn.Linear(72, N_AUX)
        self.gate = nn.Linear(N_AUX, 72, bias=False)
        self.frame = nn.Linear(72, 2)
        self.decode = nn.Sequential(
            nn.Linear(72 * 2 + 4, 80), nn.GELU(), nn.Dropout(0.15), nn.Linear(80, 2)
        )
        self.bias = nn.Parameter(torch.ones(2) * 0.5)
        with torch.no_grad():
            self.detail.bias.fill_(-3)
            self.frame.bias.fill_(-1)

    def forward(self, x, m):
        z = self.drop(x.transpose(1, 2)).transpose(1, 2)
        h = self.projection(z)
        for d, layer in zip((1, 3, 9), self.cells, strict=True):
            h = h + layer(local(h, m, d))
        h = self.norm(h)
        aux = self.detail(h)
        if self.mode == "feedback":
            # Additional pathway is detached to preserve its auxiliary meaning.
            h = h + self.gate(torch.sigmoid(aux.detach()) * 3)
        q = self.frame(h)
        peak, mean = pool(torch.cat([h, q], 2), m)
        out = self.decode(torch.cat([peak, mean], 2)) + self.bias * peak[:, :, -2:]
        return out, q, aux


def meanloss(v, w):
    return (v * w).sum() / w.sum().clamp_min(1)


def branch(logits, kind):
    # Two output heads only when the two annotation policies differ.
    # Both are evaluated before either is selected.
    return torch.where(kind[:, None] > 0, logits[:, :, 0], logits[:, :, 1])


def cost(out, mode, batch):
    _, _, owner, labels, y, weight, known, valid = batch
    window, cell, aux = out
    select = known if mode == "separate" else torch.ones_like(known)
    bce = F.binary_cross_entropy_with_logits
    w = weight[:, None]
    main = meanloss(bce(branch(window, select), labels, reduction="none"), owner * w)
    detail = meanloss(
        bce(branch(cell, select), y[:, :, 0], reduction="none"), valid * w
    )
    result = main + 0.52 * detail
    if mode == "base":
        return result

    # Sparse labels have capped positive weights. Unknown classes in the
    # other corpus are not trained as negatives.
    def group(i, j, positive):
        z = aux[:, :, i:j]
        val = bce(
            z,
            y[:, :, 1 + i : 1 + j],
            pos_weight=z.new_tensor(positive),
            reduction="none",
        )
        return meanloss(val.mean(-1), valid * w * known[:, None])

    if mode != "environment":
        result = result + 1.3 * group(0, 8, 4.0)
    if mode != "canine":
        result = result + 1.65 * group(8, N_AUX, 5.0)
    return result


def proof():
    torch.manual_seed(53)
    a = torch.randn(3, 100, COLS)
    m = torch.arange(100)[None, :] < torch.tensor([7, 83, 100])[:, None]
    for mode in MODES:
        net = Branch(mode).eval()
        reference = net(a, m)
        b = a.clone()
        b[~m] = 100
        test = net(b, m)
        if not torch.allclose(reference[0], test[0], atol=1e-6):
            raise ValueError("padding")
        if not torch.allclose(reference[1][m], test[1][m], atol=1e-6):
            raise ValueError("cell")
        y = torch.zeros((3, 100, N_AUX + 1))
        batch = [
            a,
            m,
            torch.ones(3, 19, dtype=torch.bool),
            torch.zeros(3, 19),
            y,
            torch.ones(3),
            torch.tensor([1.0, 0.0, 1.0]),
            m,
        ]
        loss = cost(reference, mode, batch)
        y[1, :, 1:] = 1.0
        if not torch.equal(loss, cost(reference, mode, batch)):
            raise ValueError("missing classes")
        cost(test, mode, batch).backward()
        if mode != "base" and net.detail.weight.grad is None:
            raise ValueError("gradient")
    print("padding and missing-label checks passed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    proof()
