"""Fold-independent base training with deterministic CPU prediction."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from bags26 import average
from cache11 import CACHE
from clean14 import usable
from data53 import HOME, MODELS, RES, load, train_annotations
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from net53 import MIXED, MODES, Branch, cost


def config(mode, a):
    if mode == "voice":
        parts = ["strong"]
        model = "base"
    else:
        model = mode
        parts = HOME + (["strong"] if mode in MIXED else [])
    return {
        "key": mode,
        "mode": model,
        "parts": parts,
        "seeds": a.seeds,
        "epochs": a.epochs,
        "batch": a.batch,
    }


def names(c):
    out = {}
    if "room" in c["parts"]:
        out["cal"] = "w53_" + c["mode"]
    if "strong" in c["parts"]:
        out["valid"] = "b53_" + c["mode"]
    return out


def norm(x, mu, sd):
    return ((x.float() - mu) / sd).clamp_(-6, 6)


def samples(data, parts):
    batches = tuple(
        torch.cat([torch.from_numpy(data[p][k]) for p in parts], 0)
        for k in range(len(data[parts[0]]))
    )
    x = batches[0]
    # Use the non-duplicated valid training cells for normalization.
    a = x[:, ::5][batches[-1][:, ::5]].float()
    sd, mu = torch.std_mean(a, dim=0, correction=0)
    sd = sd.clamp_min(0.001)
    return batches, mu, sd


@torch.inference_mode()
def predict(p, blob, voice):
    c = blob["cfg"]
    net = Branch(c["mode"]).eval()
    x, m, owner = [torch.from_numpy(u) for u in load(p)]
    index = int(voice and c["mode"] == "separate")
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite")
    z = []
    for state in blob["states"]:
        net.load_state_dict(state)
        pieces = []
        for i in range(0, len(x), 48):
            sl = slice(i, i + 48)
            a = norm(x[sl], blob["mu"], blob["sd"])
            q = net(a, m[sl])[0][:, :, index]
            pieces.append(q[owner[sl]].numpy())
        z.append(np.concatenate(pieces))
    a = np.mean(z, 0)
    if not np.isfinite(a).all() or len(a) != len(boundaries(p)[0]):
        raise ValueError("grid")
    return a


def apply(p, key):
    c = json.loads((RES / (key + ".json")).read_text())["cfg"]
    blob = torch.load(
        MODELS / (c["key"] + ".pt"), map_location="cpu", weights_only=True
    )
    if c != blob["cfg"] or key not in names(c).values():
        raise ValueError("metadata")
    z = predict(p, blob, key.startswith("b53_"))
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def fit(c, training):
    if all((RES / (name + ".json")).exists() for name in names(c).values()):
        for name in names(c).values():
            if json.loads((RES / (name + ".json")).read_text())["cfg"] != c:
                raise ValueError("recipe")
        return
    start = time.time()
    print(c, time.strftime("%T"), flush=True)
    (a, mu, sd) = training
    states = []
    curves = []
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Branch(c["mode"])
        avg = deepcopy(net)
        opt = torch.optim.AdamW(net.parameters(), lr=0.00165, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, c["epochs"], eta_min=0.00007
        )
        curve = []
        for ep in range(1, c["epochs"] + 1):
            loss = []
            ids = rng.permutation(len(a[0]))
            for i in range(0, len(ids), c["batch"]):
                ix = torch.from_numpy(ids[i : i + c["batch"]])
                batch = [q.index_select(0, ix) for q in a]
                opt.zero_grad(set_to_none=True)
                z = net(norm(batch[0], mu, sd), batch[1])
                v = cost(z, c["mode"], batch)
                v.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                loss.append(v.detach())
            sched.step()
            curve.append(float(torch.stack(loss).mean()))
            if not np.isfinite(curve[-1]):
                raise ValueError("diverged")
            if ep > c["epochs"] // 2:
                average(avg, net, ep - c["epochs"] // 2)
            if ep == 1 or ep % 4 == 0:
                print(
                    c["key"],
                    seed,
                    ep,
                    round(curve[-1], 5),
                    round(time.time() - start, 1),
                    time.strftime("%T"),
                    flush=True,
                )
        curves.append(curve)
        states.append(avg.state_dict())
    blob = {"states": states, "mu": mu, "sd": sd, "cfg": c}
    torch.save(blob, MODELS / (c["key"] + ".pt"))
    reload = torch.load(
        MODELS / (c["key"] + ".pt"), weights_only=True, map_location="cpu"
    )
    for p, name in names(c).items():
        voice = p == "valid"
        a = predict(p, blob, voice)
        b = predict(p, reload, voice)
        if not np.array_equal(a, b):
            raise ValueError("reload mismatch")
        np.save(CACHE / p / (name + ".npy"), a)
        if not voice:
            np.save(CACHE / "weak" / (name + ".npy"), predict("weak", reload, False))
        ok = usable(p)[boundaries(p)[0]]
        diag = stats(a[ok], truth(p)[ok])
        display(name, diag)
        save(
            {
                "cfg": c,
                "diagnostic": diag,
                "training_loss": curves,
                "reload_exact": True,
            },
            RES / (name + ".json"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=["voice", *MODES])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seeds", nargs="+", type=int, default=[5303, 5309, 5323])
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = train_annotations()
    data = {}
    last = None
    tr = None
    for mode in args.modes:
        c = config(mode, args)
        if last != c["parts"]:
            tr = None
            for p in c["parts"]:
                if p not in data:
                    data[p] = load(p, table)
            tr = samples(data, c["parts"])
            last = c["parts"]
        fit(c, tr)
