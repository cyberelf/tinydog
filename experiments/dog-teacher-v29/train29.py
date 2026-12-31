"""Train with all clips seen once per epoch and average the last half of the epochs."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from assets29 import MODELS, RES
from bags26 import average
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from fusion29 import MODES, Net, gather, loss, prepare
from learn13 import truth
from learning import display, save, stats
from train25 import schedule

SETS = {"b29": ["strong"], "w29": ["room"], "w29more": ["room", "animal", "extra"]}


@torch.inference_mode()
def predict(net, d, device):
    net.eval()
    loc = d.n.cumsum() - d.n
    output = [None] * len(loc)
    for span, ids in schedule(d.n, 8100, None):
        x, _, m = gather(d, loc, span, ids, device)
        z = net(x, m)[0][:, ::5, 2].cpu().numpy()
        for i, k in enumerate(ids):
            limit = max(1, int(d.samples[k] // 8000) - 1)
            if z.shape[1] < limit:
                raise ValueError("incomplete recording")
            output[k] = z[i, :limit]
    result = np.concatenate(output)
    if not np.isfinite(result).all():
        raise ValueError("bad predictions")
    return result


def store(p, key, z):
    if len(z) != len(boundaries(p)[0]):
        raise ValueError("wrong grid")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def fit(c, d, dev, device):
    name = c["key"]
    path = RES / (name + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("recipe changed")
        return
    p = c["dev"]
    ok = usable(p)[boundaries(p)[0]]
    y = truth(p)[ok]
    loc = d.n.cumsum() - d.n
    snapshots = []
    pred = []
    print(name, d.a.shape, len(d.n), time.strftime("%T"), flush=True)
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(c["mode"]).to(device)
        if not snapshots:
            print(
                name, "parameters", sum(v.numel() for v in net.parameters()), flush=True
            )
        aux = deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.05)
        stages = c["epochs"]
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, stages, eta_min=0.0001)
        count = 0
        for epoch in range(1, stages + 1):
            net.train()
            values = []
            for span, ids in schedule(d.n, c["budget"], rng):
                x, label, mask = gather(d, loc, span, ids, device)
                w = torch.from_numpy(d.weights[ids]).to(device)
                opt.zero_grad(set_to_none=True)
                q = net(x, mask)[0]
                f = loss(q, label, mask, w, x[:, :, -1], c["mode"] == "speechweight")
                f.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
                opt.step()
                values.append(f.detach())
            decay.step()
            if epoch > stages // 2:
                count += 1
                average(aux, net, count)
            if epoch in (1, stages // 2, stages):
                z = predict(aux if count else net, dev, device)
                avg = float(torch.stack(values).mean().cpu())
                display(
                    f"{name} {seed} {epoch} {time.strftime('%T')} {avg:.4f}",
                    stats(z[ok], y),
                )
        pred.append(z)
        snapshots.append(
            {k: v.detach().cpu().clone() for k, v in aux.state_dict().items()}
        )
    est = store(p, name, np.mean(pred, axis=0).astype("f"))
    r = stats(est[ok], y)
    display("average " + name, r)
    torch.save(
        {
            "cfg": c,
            "mu": torch.from_numpy(d.mu),
            "sd": torch.from_numpy(d.sd),
            "states": snapshots,
        },
        MODELS / (name + ".pt"),
    )
    save(
        {
            "cfg": c,
            "files": len(loc),
            "metrics": r,
            "params": sum(v.numel() for v in net.parameters()),
        },
        path,
    )


def apply(p, name, device="cpu"):
    state = torch.load(MODELS / (name + ".pt"), map_location="cpu", weights_only=True)
    c = state["cfg"]
    if json.loads((RES / (name + ".json")).read_text())["cfg"] != c:
        raise ValueError("checkpoint mismatch")
    data = prepare([p], (state["mu"].numpy(), state["sd"].numpy()))
    net = Net(c["mode"]).to(device)
    pred = []
    for v in state["states"]:
        net.load_state_dict(v)
        pred.append(predict(net, data, device))
    return store(p, name, np.mean(pred, axis=0).astype("f"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=SETS)
    ap.add_argument("modes", nargs="+", choices=MODES)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", nargs="+", type=int, default=[2903, 2909, 2917])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--weak-only", action="store_true")
    ap.add_argument("--defer-weak", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    parts = SETS[a.set]
    p = "valid" if a.set == "b29" else "cal"
    if not a.weak_only:
        ds = prepare(parts)
        dev = prepare([p], (ds.mu, ds.sd))
        for mode in a.modes:
            cfg = {
                "key": a.set + "_" + mode,
                "mode": mode,
                "parts": parts,
                "seeds": a.seeds,
                "epochs": a.epochs,
                "budget": a.budget,
                "dev": p,
            }
            fit(cfg, ds, dev, a.device)
        del ds, dev
    if p == "cal" and not a.defer_weak:
        for mode in a.modes:
            apply("weak", a.set + "_" + mode, a.device)
