"""Train only the late GRU and timing readout. Freeze all pretrained acoustic encoders."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from bags26 import average
from cache11 import CACHE
from clean14 import usable
from clock32 import PARTS, block
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from network32 import MODES, Detector, cost
from taps32 import MODELS, RES


@torch.inference_mode()
def predict(net, data, device, bs=64):
    x, mask = data
    net.eval()
    out = []
    for i in range(0, len(x), bs):
        h = torch.tensor(x[i : i + bs], device=device, dtype=torch.float32)
        z = net(h)[1][:, ::2].cpu().numpy()
        out.append(z[mask[i : i + bs]])
    scores = np.concatenate(out)
    if not np.isfinite(scores).all() or len(scores) != int(mask.sum()):
        raise ValueError("prediction grid")
    return scores


def saveout(key, p, z):
    if len(z) != len(boundaries(p)[0]):
        raise ValueError("missing windows")
    np.save(CACHE / p / (key + ".npy"), z)
    return z


def epoch(net, data, optimizer, c, rng, device):
    net.train()
    x, y, w = data
    order = rng.permutation(len(x))
    losses = []
    for a in range(0, len(x), c["batch"]):
        ids = order[a : a + c["batch"]]
        obs = torch.as_tensor(x[ids], device=device, dtype=torch.float32)
        label = torch.as_tensor(y[ids], device=device)
        weights = torch.as_tensor(w[ids], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = cost(net(obs), label, weights, net.mode == "focus")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
        optimizer.step()
        losses.append(loss.detach())
    value = float(torch.stack(losses).mean().cpu())
    if not np.isfinite(value):
        raise ValueError("training diverged")
    return value


def fit(c, train, dev, device):
    name = c["name"]
    path = RES / (name + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != c:
            raise ValueError("changed config")
        return
    p = c["dev"]
    use = usable(p)[boundaries(p)[0]]
    y = truth(p)[use]
    start = time.time()
    print(name, train[0].shape, time.strftime("%T"), flush=True)
    predictions = []
    states = []
    curves = []
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Detector(c["mode"]).to(device)
        avg = deepcopy(net).eval()
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": net.rnn.parameters(),
                    "lr": 0.0011 if net.mode == "cold" else 0.00034,
                },
                {
                    "params": [
                        v for k, v in net.named_parameters() if not k.startswith("rnn.")
                    ],
                    "lr": 0.0012,
                },
            ],
            weight_decay=0.025,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, c["epochs"], eta_min=0.000035
        )
        curve = []
        count = 0
        for j in range(1, c["epochs"] + 1):
            loss = epoch(net, train, optimizer, c, rng, device)
            curve.append(loss)
            sched.step()
            if j > c["epochs"] // 2:
                count += 1
                average(avg, net, count)
            print(
                name,
                seed,
                j,
                round(loss, 5),
                round(time.time() - start, 1),
                time.strftime("%T"),
                flush=True,
            )
        v = predict(avg, dev, device)
        predictions.append(v)
        states.append(
            {k: v.detach().cpu().clone() for k, v in avg.state_dict().items()}
        )
        curves.append(curve)
        display(name + " " + str(seed), stats(v[use], y))
    q = saveout(name, p, np.mean(predictions, axis=0).astype("f"))
    summary = stats(q[use], y)
    display(name, summary)
    torch.save({"cfg": c, "states": states}, MODELS / (name + ".pt"))
    save(
        {
            "cfg": c,
            "diagnostic": summary,
            "training_loss": curves,
            "trainable": sum(v.numel() for v in net.parameters() if v.requires_grad),
        },
        path,
    )


def apply(p, key, device="cpu"):
    state = torch.load(MODELS / (key + ".pt"), map_location="cpu", weights_only=True)
    c = state["cfg"]
    if c != json.loads((RES / (key + ".json")).read_text())["cfg"]:
        raise ValueError("checkpoint mismatch")
    d = block(p)
    net = Detector(c["mode"]).to(device)
    pred = []
    for s in state["states"]:
        net.load_state_dict(s)
        pred.append(predict(net, d, device))
    return saveout(key, p, np.mean(pred, 0).astype("f"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("branch", choices=PARTS)
    a.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    a.add_argument("--seeds", nargs="+", type=int, default=[3203, 3209])
    a.add_argument("--device", default="cpu")
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--epochs", type=int, default=12)
    arg = a.parse_args()
    torch.set_num_threads(2)
    p = "valid" if arg.branch == "b32" else "cal"
    parts = PARTS[arg.branch]
    src = [block(t, True) for t in parts]
    train = [np.concatenate(s, 0) for s in zip(*src, strict=True)]
    del src
    dev = block(p)
    for mode in arg.modes:
        key = arg.branch + "_" + mode
        config = {
            "name": key,
            "mode": mode,
            "parts": parts,
            "seeds": arg.seeds,
            "dev": p,
            "epochs": arg.epochs,
            "batch": arg.batch,
        }
        fit(config, train, dev, arg.device)
        if p == "cal":
            apply("weak", key, arg.device)
