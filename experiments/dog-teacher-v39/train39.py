"""Compare learned stem selection with a matched frontend and direct pooling."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from bags26 import average
from cache11 import CACHE
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from source39 import MODELS, MODES, PARTS, RES, Sources, data, loss


class Records:
    def __init__(self, parts, stats=None):
        self.training = stats is None
        items = [data(p, self.training) for p in parts]
        rows = [
            np.concatenate(v) if len(v) > 1 else v[0] for v in zip(*items, strict=True)
        ]
        del items
        main, stems, self.n = rows[:3]
        self.first = self.n.cumsum() - self.n
        if self.training:
            self.y = torch.from_numpy(rows[-1])
            self.mu = main.mean(0, dtype="d").astype("f")
            self.sd = np.maximum(0.01, main.std(0, dtype="d")).astype("f")
        else:
            self.mu, self.sd = stats
        self.x = torch.from_numpy(((main - self.mu) / self.sd).clip(-5, 5))
        self.z = torch.from_numpy(stems)
        if len(self.x) != self.n.sum():
            raise ValueError("shape")

    def batches(self, rng=None):
        ids = np.arange(len(self.n))
        if rng is not None:
            rng.shuffle(ids)
        ids = ids[np.argsort(self.n[ids], kind="stable")]
        batches = [ids[i : i + 64] for i in range(0, len(ids), 64)]
        if rng is not None:
            rng.shuffle(batches)
        for idx in batches:
            times = np.arange(self.n[idx].max())
            keep = times[None, :] < self.n[idx, None]
            row = self.first[idx, None] + np.minimum(
                times[None, :], self.n[idx, None] - 1
            )
            yield row, torch.from_numpy(keep), self.x[row], self.z[row]


@torch.inference_mode()
def predict(net, a):
    net.eval()
    z = np.full(len(a.x), np.nan, dtype="f")
    for row, m, x, t in a.batches():
        v = net(x, t, m)[0]
        z[row[m.numpy()]] = v[m].numpy()
    if not np.isfinite(z).all():
        raise ValueError("decision")
    return z


def evaluate(p, key, net, states, batch):
    v = []
    for st in states:
        net.load_state_dict(st)
        v.append(predict(net, batch))
    z = np.mean(v, 0)
    if len(z) != len(boundaries(p)[0]):
        raise ValueError("window count")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def fit(c, tr, dev):
    key = c["key"]
    path = RES / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("configuration")
        return
    p = c["dev"]
    states = []
    curves = []
    print(key, len(tr.n), time.strftime("%T"), flush=True)
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Sources(len(tr.mu), c["mode"])
        avg = deepcopy(net)
        op = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            op, c["epochs"], eta_min=0.00008
        )
        curve = []
        for ep in range(c["epochs"]):
            net.train()
            ls = []
            for row, m, x, t in tr.batches(rng):
                op.zero_grad(set_to_none=True)
                v = loss(net, net(x, t, m), tr.y[row], m)
                v.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.8)
                op.step()
                ls.append(v.detach())
            curve.append(torch.stack(ls).mean().item())
            if not np.isfinite(curve[-1]):
                raise ValueError("training loss")
            sched.step()
            if ep >= c["epochs"] // 2:
                average(avg, net, ep + 1 - c["epochs"] // 2)
        curves.append(curve)
        states.append(avg.state_dict())
        print(
            key,
            seed,
            round(curve[0], 5),
            round(curve[-1], 5),
            time.strftime("%T"),
            flush=True,
        )
    preds = evaluate(p, key, net, states, dev)
    keep = usable(p)[boundaries(p)[0]]
    d = stats(preds[keep], truth(p)[keep])
    display(key, d)
    torch.save(
        {
            "states": states,
            "cfg": c,
            "mu": torch.from_numpy(tr.mu),
            "sd": torch.from_numpy(tr.sd),
        },
        MODELS / (key + ".pt"),
    )
    if p == "cal":
        evaluate("weak", key, net, states, Records(["weak"], (tr.mu, tr.sd)))
    save(
        {
            "cfg": c,
            "diagnostic": d,
            "training_loss": curves,
            "files": len(tr.n),
            "windows": len(tr.x),
        },
        path,
    )


def apply(p, key):
    state = torch.load(MODELS / (key + ".pt"), weights_only=True, map_location="cpu")
    c = state["cfg"]
    if c != json.loads((RES / (key + ".json")).read_text())["cfg"]:
        raise ValueError("metadata")
    tr = Records([p], (state["mu"].numpy(), state["sd"].numpy()))
    net = Sources(len(tr.mu), c["mode"])
    return evaluate(p, key, net, state["states"], tr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("branch", choices=PARTS)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seeds", type=int, nargs="+", default=[3907, 3911, 3917])
    a = ap.parse_args()
    torch.set_num_threads(1)
    parts = PARTS[a.branch]
    p = "valid" if parts == ["strong"] else "cal"
    tr = Records(parts)
    val = Records([p], (tr.mu, tr.sd))
    for mode in a.modes:
        fit(
            {
                "key": a.branch + "_" + mode,
                "parts": parts,
                "mode": mode,
                "dev": p,
                "seeds": a.seeds,
                "epochs": a.epochs,
            },
            tr,
            val,
        )
