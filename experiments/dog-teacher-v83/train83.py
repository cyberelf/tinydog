"""Keep every training channel separate from development, and fit all epochs before evaluation."""

import argparse
import time
from copy import deepcopy

import numpy as np
import torch
from basis83 import MODELS, RES
from learn13 import truth
from learning import save
from multi83 import MODES, SEEDS, Net, Recordings, loss, predict
from sklearn.metrics import average_precision_score

ORDER = ["plain", "types", "attention", "brief", "hard", "vocal", "base"]


@torch.no_grad()
def proof(net, data):
    net.eval()
    a = int(data.use[np.argmin(data.n[data.use])])
    b = int(data.use[np.argmax(data.n[data.use])])
    x, m, _ = data.pull([a])
    z, s = net(x, m)
    x1, m1, _ = data.pull([a, b], 17)
    noise = torch.randn_like(x1)
    u, r = net(torch.where(m1[:, :, None], x1, noise), m1)
    mx = max(
        float((u[:1, : z.shape[1]] - z).abs().max()), float((r[:1] - s).abs().max())
    )
    changed = int(
        ((u[:1, : z.shape[1]] >= 0) != (z >= 0)).sum()
        + ((r[:1] >= 0) != (s >= 0)).sum()
    )
    if not mx < 1.0e-4 or changed:
        raise ValueError(("padding", mx, changed))
    return dict(
        short=int(data.n[a]), long=int(data.n[b]), max_error=mx, changes=changed
    )


def path(mode, seed):
    return MODELS / f"{mode}_{seed}.pt"


def load(mode, seed):
    net = Net(mode)
    net.load_state_dict(
        torch.load(path(mode, seed), map_location="cpu", weights_only=True)
    )
    return net.eval()


def fit(mode, seed, d, epochs=14):
    key = f"{mode}_{seed}"
    art = RES / (key + ".json")
    if art.is_file() and path(mode, seed).is_file():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(mode)
    before = proof(net, d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.036)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1.4e-4
    )
    avg = None
    start = time.time()
    curve = []
    for epoch in range(epochs):
        net.train()
        batches = d.batches(rng)
        if not np.array_equal(np.sort(np.concatenate(batches)), d.use):
            raise ValueError("missing train file")
        total = []
        for ids in batches:
            x, m, y = d.pull(ids)
            opt.zero_grad(set_to_none=True)
            v = loss(net, x, m, y)
            v.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total.append(float(v.detach()))
        clock.step()
        if epoch >= epochs // 2:
            if avg is None:
                avg = deepcopy(net.state_dict())
            else:
                for k, w in net.state_dict().items():
                    avg[k].lerp_(w, 1.0 / (epoch - epochs // 2 + 1))
        curve.append(float(np.mean(total)))
        print(
            key,
            epoch + 1,
            round(curve[-1], 5),
            round(time.time() - start, 2),
            time.strftime("%T"),
            flush=True,
        )
    net.load_state_dict(avg)
    after = proof(net, d)
    dest = path(mode, seed)
    tmp = dest.with_suffix(".part")
    torch.save(net.state_dict(), tmp)
    tmp.replace(dest)
    reloaded = load(mode, seed)
    for a, b in zip(reloaded.parameters(), net.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    save(
        dict(
            mode=mode,
            seed=seed,
            files=len(d.use),
            trainable=sum(p.numel() for p in net.parameters()),
            loss=curve,
            initial=before,
            fitted=after,
        ),
        art,
    )


def output(d, mode):
    results = [predict(load(mode, seed), d) for seed in SEEDS]
    return tuple(np.mean(v, axis=0) for v in zip(*results, strict=True))


def dev(data, mode):
    a, b = output(data, mode)
    detail = {
        "scene": float(average_precision_score(truth("valid", "dog"), b[:, 0])),
        "windows": float(average_precision_score(truth("valid"), a[:, 0])),
    }
    print(mode, detail, flush=True)
    save(detail, RES / (mode + "_quality83.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", choices=MODES, nargs="+")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    d = Recordings("strong", True)
    v = Recordings("valid")
    for mode in args.modes:
        for seed in SEEDS:
            fit(mode, seed, d)
        dev(v, mode)


if __name__ == "__main__":
    main()
