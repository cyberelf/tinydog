"""Full recordings in length buckets. Never use development labels to pick epochs."""

import argparse
import json
import time

import numpy as np
import torch
from cache11 import CACHE
from cells25 import MODELS, RES, features, layout, training
from clean14 import usable
from fit12 import boundaries
from learn13 import truth
from learning import display, save, stats
from model25 import Network, criterion


def specs():
    data = {}
    for pref, parts in (
        ("b25", ["strong"]),
        ("w25", ["room"]),
        ("w25more", ["room", "animal", "extra"]),
    ):
        for kind in ("direct", "hazard", "crf"):
            name = pref + "_" + kind
            data[name] = dict(
                key=name,
                kind=kind,
                parts=parts,
                check="valid" if pref == "b25" else "cal",
            )
    return data


def schedule(lengths, time_budget, order):
    buckets = (40, 80, 100, 120, 200, 320, 480, 640, max(650, int(max(lengths))))
    prev = 0
    entries = []
    for span in buckets:
        ids = np.flatnonzero((lengths > prev) & (lengths <= span))
        prev = span
        if len(ids) == 0:
            continue
        if order is not None:
            order.shuffle(ids)
        b = max(1, min(192, time_budget // span))
        for k in range(0, len(ids), b):
            entries.append((span, ids[k : k + b]))
    if order is not None:
        order.shuffle(entries)
    if sum(len(a) for _, a in entries) != len(lengths):
        raise ValueError("bad coverage")
    return entries


def normalized(x, mu, sd):
    return ((x.astype("f") - mu) / sd).clip(-6.0, 6.0)


def source(c, device):
    data = []
    for p in c["parts"]:
        x, y, n, hit = training(p)
        weights = np.ones(len(n), "f")
        if p == "extra":
            weights *= np.where(hit, 0.80, 0.24)
        if p == "animal":
            weights *= 0.63
        data.append((x, y, n, weights))
    x, y, n, w = [np.concatenate(k) for k in zip(*data, strict=True)]
    del data
    mu = x.mean(0, dtype="d").astype("f")
    sd = np.maximum(0.005, x.std(0, dtype="d")).astype("f")
    pack = torch.tensor(np.column_stack([normalized(x, mu, sd), y]), device=device)
    return pack, n, w, mu, sd


def sample(pack, n, start, span, ids):
    # Gather an entire recording and pad only after its natural end.
    time = np.arange(span)[None, :]
    mask = time < n[ids, None]
    idx = start[ids, None] + np.minimum(time, n[ids, None] - 1)
    return pack[torch.as_tensor(idx, device=pack.device)], torch.as_tensor(
        mask, device=pack.device
    )


def examples(p, mu, sd, device):
    _, n, lengths, start = layout(p)
    x = torch.tensor(normalized(features(p), mu, sd), device=device)
    return x, n, lengths, start


@torch.no_grad()
def predict(net, pack):
    net.eval()
    x, n, l, start = pack
    buf = [None] * len(l)
    for span, ids in schedule(l, 9000, None):
        obs, m = sample(x, l, start, span, ids)
        z, _, r = net(obs, m)
        values = torch.stack([z[:, ::5, 2], r[:, ::5, 2]], -1).cpu().numpy()
        for j, i in enumerate(ids):
            k = max(1, int(n[i] // 8000) - 1)
            if k > values.shape[1]:
                raise ValueError("short prediction")
            buf[i] = values[j, :k]
    result = np.vstack(buf)
    if not np.isfinite(result).all():
        raise ValueError("bad scores")
    return result


def write(p, key, v):
    if len(v) != len(boundaries(p)[0]):
        raise ValueError("missing outputs")
    z = v[:, 0]
    np.save(CACHE / p / (key + ".npy"), z)
    if not key.endswith("direct"):
        np.save(CACHE / p / (key + "_aux.npy"), v[:, 1])
        np.save(CACHE / p / (key + "_mix.npy"), 0.58 * z + 0.42 * v[:, 1])
    return z


def apply(p, key, device="cpu"):
    info = json.loads((RES / (key + ".json")).read_text())
    d = torch.load(MODELS / (key + ".pt"), map_location="cpu", weights_only=True)
    if d["recipe"] != info["cfg"]:
        raise ValueError("recipe mismatch")
    mu, sd = d["mu"].numpy(), d["sd"].numpy()
    net = Network(len(mu), info["cfg"]["kind"]).to(device)
    inputs = examples(p, mu, sd, device)
    pred = []
    for state in d["states"]:
        net.load_state_dict(state)
        pred.append(predict(net, inputs))
    return write(p, key, np.mean(pred, 0))


def fit(key, device, epochs, seeds, budget):
    c = specs()[key]
    cfg = dict(**c, epochs=epochs, seeds=seeds, budget=budget)
    target = RES / (key + ".json")
    if target.is_file():
        if json.loads(target.read_text())["cfg"] != cfg:
            raise ValueError("recipe changed")
        return
    pack, n, w, mu, sd = source(c, device)
    start = n.cumsum() - n
    p = c["check"]
    good = usable(p)[boundaries(p)[0]]
    validation = examples(p, mu, sd, device)
    y = truth(p)[good]
    pred = []
    snapshots = []
    print(key, len(n), pack.shape, time.strftime("%T"), flush=True)
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Network(len(mu), c["kind"]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0020, weight_decay=0.045)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=0.00010
        )
        for epoch in range(1, epochs + 1):
            net.train()
            total = []
            for span, ids in schedule(n, budget, rng):
                raw, m = sample(pack, n, start, span, ids)
                inputs, label = raw[:, :, :-6], raw[:, :, -6:]
                opt.zero_grad(set_to_none=True)
                value = criterion(
                    net(inputs, m), label, torch.tensor(w[ids], device=device), m
                )
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
                opt.step()
                total.append(value.detach())
            sched.step()
            if epoch in (1, 2, 5, 10, 15, 20, epochs):
                loss = float(torch.stack(total).mean().cpu())
                v = predict(net, validation)
                q = stats(v[good, 0], y)
                display(
                    key
                    + " "
                    + str(seed)
                    + " "
                    + str(epoch)
                    + " "
                    + time.strftime("%T")
                    + " %.4f" % loss,
                    q,
                )
            if epoch == epochs:
                pred.append(v)
                snapshots.append(
                    {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                )
    result = np.mean(pred, 0)
    write(p, key, result)
    torch.save(
        dict(
            recipe=cfg,
            mu=torch.from_numpy(mu),
            sd=torch.from_numpy(sd),
            states=snapshots,
        ),
        MODELS / (key + ".pt"),
    )
    names = [key] if key.endswith("direct") else [key, key + "_aux", key + "_mix"]
    metrics = {}
    for k in names:
        q = stats(np.load(CACHE / p / (k + ".npy"))[good], y)
        display("average " + k, q)
        metrics[k] = q
    save(
        dict(
            cfg=cfg,
            metrics=metrics,
            params=sum(t.numel() for t in net.parameters()),
            files=len(n),
        ),
        target,
    )
    if p == "cal":
        apply("weak", key, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=specs())
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2503, 2507, 2521])
    ap.add_argument("--budget", type=int, default=6200)
    args = ap.parse_args()
    torch.set_num_threads(2)
    for k in args.keys:
        fit(k, args.device, args.epochs, args.seeds, args.budget)
