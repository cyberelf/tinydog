"""Two fixed seeds per recipe. Weight-average the last six passes over training files."""

import argparse
import gc
import time

import numpy as np
import torch
from inputs92 import DEV, MODELS, PART, RES, TMP, build_cache, combine, infer_pack
from learning import save
from mil92 import Network, batches, normal, pack, parity, predict, train_loss

BASE = ("room", "strong", "animal", "extra")
RECIPES = {
    "source": dict(parts=BASE, common=False),
    "added": dict(parts=(*BASE, PART), common=False),
    "play": dict(parts=(*BASE, "play"), common=False),
    "all": dict(parts=(*BASE, "play", PART), common=False),
    "merged": dict(parts=(*BASE, "play", PART), common=True),
    "hard": dict(parts=(*BASE, "play", PART), common=False, hard=True),
}
SEEDS = (9203, 9209)
EPOCHS = 13


def fit(name, c, seed, data):
    dest = MODELS / f"{name}_{seed}.pt"
    if dest.exists():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = data.x.shape[1]
    mean, std = normal(data.x)
    net = Network(d, common=c["common"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.028)
    avg = torch.optim.swa_utils.AveragedModel(net)
    losses = []
    t = time.time()
    for epoch in range(EPOCHS):
        net.train()
        freq = []
        for ids in batches(data.n, 48, rng):
            opt.zero_grad(set_to_none=True)
            loss = train_loss(net, pack(data, ids, mean, std, training=True), c)
            if not torch.isfinite(loss):
                raise ValueError("loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.5)
            opt.step()
            freq.append(float(loss.detach()))
        for param in opt.param_groups:
            param["lr"] = 0.00028 + 0.00152 * (
                0.5 + 0.5 * np.cos(np.pi * (epoch + 1) / EPOCHS)
            )
        if epoch >= EPOCHS - 6:
            avg.update_parameters(net)
        losses.append(float(np.mean(freq)))
        if epoch in [0, 3, 7, EPOCHS - 1]:
            print(
                name,
                seed,
                epoch + 1,
                round(losses[-1], 5),
                round(time.time() - t, 1),
                time.strftime("%T"),
                flush=True,
            )
    model = avg.module.eval()
    err = parity(model, data, mean, std)
    np.savez(MODELS / f"{name}_norm.npz", mean=mean, std=std)
    save(
        dict(
            recipe=c,
            seed=seed,
            loss=losses,
            batch_error=err,
            parameters=sum(x.numel() for x in net.parameters()),
            sequences=len(data.n),
            windows=len(data.x),
            timed=int((data.y[:, 0] >= 0).sum()),
            unobserved_bags=int((data.cls[:, 0] < 0).sum()),
        ),
        RES / f"{name}_{seed}.json",
    )
    staged = dest.with_suffix(".tmp")
    torch.save(model.state_dict(), staged)
    staged.replace(dest)


def infer(d, name, voice):
    with np.load(MODELS / f"{name}_norm.npz") as f:
        mu, std = f["mean"], f["std"]
    out = []
    for seed in SEEDS:
        net = Network(len(mu), common=RECIPES[name]["common"])
        net.load_state_dict(
            torch.load(
                MODELS / f"{name}_{seed}.pt", map_location="cpu", weights_only=True
            ),
            strict=True,
        )
        out.append(predict(net, d, mu, std, voice))
    return tuple(np.mean(v, 0) for v in zip(*out, strict=True))


def variant(name):
    c = RECIPES[name]
    if not all((MODELS / f"{name}_{s}.pt").exists() for s in SEEDS):
        data = combine([build_cache(p, "rhythm") for p in c["parts"]])
        for seed in SEEDS:
            fit(name, c, seed, data)
        del data
        gc.collect()
    for p in DEV:
        d = infer_pack(p, "rhythm")
        a, b = infer(d, name, p == "valid")
        np.savez(TMP / (p + "_" + name + ".npz"), window=a, scene=b)
        print("prediction", name, p, len(a), len(b), time.strftime("%T"), flush=True)
        del d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", choices=RECIPES, nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(2)
    for k in a.names:
        variant(k)
