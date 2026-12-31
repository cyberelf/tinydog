"""Train distance estimators on the V31 schedule. Each fold uses original validation labels."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from bags26 import average
from cache11 import CACHE
from clean14 import usable
from field33 import MODELS, PARTS, RES
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from signed33 import MODES, Net, cost, prepare
from train25 import examples, predict, sample, schedule


def store(p, name, z):
    if len(z) != len(boundaries(p)[0]) or not np.isfinite(z).all():
        raise ValueError("invalid decision grid")
    np.save(CACHE / p / (name + ".npy"), z)
    return z


def fit(c, ds, dev, device):
    name = c["name"]
    path = RES / (name + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("config mismatch")
        return
    p = c["dev"]
    if p != ("valid" if c["parts"] == ["strong"] else "cal") or len(dev[1]) != len(
        usable(p)
    ):
        raise ValueError("wrong development split")
    good = usable(p)[boundaries(p)[0]]
    y = truth(p)[good]
    pack, n, w, mu, sd, cuts = ds
    loc = n.cumsum() - n
    states = []
    estimates = []
    d = len(mu)
    print(name, len(n), pack.shape, time.strftime("%T"), flush=True)
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(d, c["mode"]).to(device)
        avg = deepcopy(net).eval()
        count = 0
        opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.05)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, c["epochs"], eta_min=0.0001
        )
        for epoch in range(1, c["epochs"] + 1):
            net.train()
            losses = []
            for span, ids in schedule(n, c["budget"], rng):
                inputs, mask = sample(pack, n, loc, span, ids)
                v = torch.from_numpy(w[ids]).to(device)
                opt.zero_grad(set_to_none=True)
                q = net(inputs[:, :, :d], mask)
                loss = cost(net, q, inputs[:, :, d:], mask, v, cuts)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
                opt.step()
                losses.append(loss.detach())
            decay.step()
            if epoch > c["epochs"] // 2:
                count += 1
                average(avg, net, count)
            if epoch in (1, c["epochs"] // 2, c["epochs"]):
                print(
                    name,
                    seed,
                    epoch,
                    round(torch.stack(losses).mean().item(), 4),
                    time.strftime("%T"),
                    flush=True,
                )
        z = predict(avg, dev)[:, 0]
        estimates.append(z)
        states.append(
            {k: v.detach().cpu().clone() for k, v in avg.state_dict().items()}
        )
    z = store(p, name, np.mean(estimates, 0).astype("f"))
    scores = stats(z[good], y)
    display(name, scores)
    torch.save(
        {
            "cfg": c,
            "mu": torch.from_numpy(mu),
            "sd": torch.from_numpy(sd),
            "states": states,
            "cut_count": len(cuts),
        },
        MODELS / (name + ".pt"),
    )
    save(
        {
            "cfg": c,
            "files": len(n),
            "cuts": cuts.cpu().tolist(),
            "diagnostic": scores,
            "parameters": sum(v.numel() for v in net.parameters()),
        },
        path,
    )


def apply(p, name, device="cpu"):
    state = torch.load(MODELS / (name + ".pt"), weights_only=True, map_location="cpu")
    c = state["cfg"]
    if c != json.loads((RES / (name + ".json")).read_text())["cfg"]:
        raise ValueError("checkpoint")
    data = examples(p, state["mu"].numpy(), state["sd"].numpy(), device)
    net = Net(len(state["mu"]), c["mode"]).to(device)
    pred = []
    for row in state["states"]:
        net.load_state_dict(row)
        pred.append(predict(net, data)[:, 0])
    return store(p, name, np.mean(pred, 0).astype("f"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("branch", choices=PARTS)
    a.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    a.add_argument("--seeds", nargs="+", type=int, default=[3109, 3119, 3121])
    a.add_argument("--device", default="cpu")
    a.add_argument("--budget", type=int, default=6000)
    a.add_argument("--epochs", type=int, default=16)
    arg = a.parse_args()
    torch.set_num_threads(2)
    cfg = {
        "dev": "valid" if PARTS[arg.branch] == ["strong"] else "cal",
        "parts": PARTS[arg.branch],
        "seeds": arg.seeds,
        "budget": arg.budget,
        "epochs": arg.epochs,
    }
    ds = prepare(cfg, arg.device)
    dev = examples(cfg["dev"], ds[3], ds[4], arg.device)
    for mode in arg.modes:
        c = {**cfg, "mode": mode, "name": arg.branch + "_" + mode}
        fit(c, ds, dev, arg.device)
    del ds, dev
    if cfg["dev"] == "cal":
        for mode in arg.modes:
            apply("weak", arg.branch + "_" + mode, arg.device)
