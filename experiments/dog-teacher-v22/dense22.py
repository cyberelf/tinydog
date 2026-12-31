"""Apply the V14 temporal objective to matched Dog2vec representations.
Filter entire training recordings before computing any statistics.
"""

import argparse
import json
import time
import numpy as np
import torch
from cache11 import index, CACHE
from clean14 import usable
from compose14 import Detector, prepare, schedule, pick, supervision, predict, combine
from data17 import make_features
from dense11 import norm, normalize
from dog22 import tracks, RES, MODELS
from fit12 import boundaries
from learn13 import truth
from learning import stats, save, display
from tiles14 import labels
from tables11 import maps


def views(p, recipe):
    f = index(p)["files"]
    d = tracks(p)
    pieces = []
    for k in recipe:
        if k in ("first", "mid", "late"):
            i = ("first", "mid", "late").index(k)
            pieces.append(d[:, i * 768 : (i + 1) * 768])
        elif k == "tags":
            pieces.append(make_features(p)[:, :252])
        elif k == "cochlea":
            pieces.append(make_features(p)[:, 252:])
        elif k == "mobile":
            pieces.append(np.load(CACHE / p / "eff18.npy", mmap_mode="r"))
        elif k in ("atst", "passt"):
            pieces.append(maps(p, [k])[0][:, :768])
        else:
            raise ValueError(k)
    dims = [x.shape[1] for x in pieces]
    x = np.column_stack(pieces).astype("f2", copy=False)
    if x.shape != (f[-1][3], sum(dims)):
        raise ValueError("invalid features")
    return x, f, dims


def training(p, recipe):
    if p not in ("room", "strong"):
        raise ValueError("training only")
    x, f, d = views(p, recipe)
    y = labels(p)
    ok = usable(p)
    if not ok.all():
        mask = np.repeat(ok, [b - a for _, _, a, b in f])
        x = x[mask]
        y = y[mask]
        files = []
        start = 0
        for q, (k, n, a, b) in zip(ok, f, strict=True):
            if q:
                files.append((k, n, start, start + b - a))
                start += b - a
        f = files
    mu, s = norm(x)
    normalize(x, mu, s)
    return x, f, d, y, mu, s


def specs():
    out = {}
    for key, p in [("b22", "strong"), ("w22", "room")]:
        for k, v in [
            ("dog", ["first", "mid", "late"]),
            ("pair", ["tags", "cochlea", "mid", "late"]),
            ("dual", ["tags", "atst", "passt", "mid", "late"]),
            ("raw", ["tags", "cochlea", "mobile", "first"]),
        ]:
            out[key + "_" + k] = (p, v)
    return out


def fit(name, device, epochs, seeds, bs):
    p, recipe = specs()[name]
    path = RES / (name + ".json")
    cfg = dict(name=name, split=p, recipe=recipe, epochs=epochs, seeds=seeds, batch=bs)
    if path.is_file():
        if json.loads(path.read_text())["cfg"] != cfg:
            raise ValueError("changed training recipe")
        return
    target = "valid" if p == "strong" else "cal"
    src, fs, dims, y, mu, dev = training(p, recipe)
    x, a, n, tgt = prepare(src, fs, y, device)
    del src, y
    val, files, widths = views(target, recipe)
    if dims != widths:
        raise ValueError("view order")
    normalize(val, mu, dev)
    pack = prepare(val, files, None, device)
    del val
    keep = usable(target)[boundaries(target)[0]]
    gold = truth(target)[keep]
    snapshots = []
    data = []
    epoch_scores = {}
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        states = []
        net = Detector(dims).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0022, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=0.00012
        )
        print(name, seed, dims, len(a), time.strftime("%T"), flush=True)
        for ep in range(epochs):
            net.train()
            total = 0
            for j, s in schedule(a, n, rng, bs, 256):
                ii, m = pick(x, j, s, 256)
                opt.zero_grad(set_to_none=True)
                z = net(x[ii].float(), m)
                loss = supervision(z, tgt[ii], m, 0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                total += loss.detach()
            sched.step()
            if not np.isfinite(total.item()):
                raise ValueError("training failed")
            if ep >= int(epochs * 0.55) and (ep % 2 == 0 or ep + 1 == epochs):
                states.append(
                    {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                )
            if ep == 0 or (ep + 1) % 5 == 0:
                q = stats(combine(predict(net, pack, files))[keep], gold)
                display(name + " " + str(ep + 1) + " " + time.strftime("%T"), q)
                epoch_scores[str(seed) + "-" + str(ep + 1)] = q
        state = {k: torch.stack([w[k] for w in states]).mean(0) for k in states[0]}
        net.load_state_dict(state)
        data.append(predict(net, pack, files))
        output = name + "_" + str(seed) + ".pt"
        snapshots.append(output)
        torch.save(
            dict(state=state, mu=torch.from_numpy(mu), sd=torch.from_numpy(dev)),
            MODELS / output,
        )
        display(
            name + " avg " + str(seed), stats(combine(np.mean(data, 0))[keep], gold)
        )
    val = np.mean(data, 0)
    q = record(target, name, val)
    score = stats(q[keep], gold)
    save(
        dict(
            cfg=cfg, widths=dims, epochs=epoch_scores, models=snapshots, metrics=score
        ),
        path,
    )
    if target == "cal":
        del x, pack
        apply("weak", name, device)


def record(p, k, v):
    z = combine(v)
    np.save(CACHE / p / (k + "_raw.npy"), v)
    np.save(CACHE / p / (k + ".npy"), z)
    np.save(CACHE / p / (k + "_scene.npy"), v[boundaries(p)[1], 3])
    return z


def apply(p, k, device="cpu"):
    info = json.loads((RES / (k + ".json")).read_text())
    x, files, dims = views(p, info["cfg"]["recipe"])
    if dims != info["widths"]:
        raise ValueError("wrong feature count")
    data = []
    for j, file in enumerate(info["models"]):
        state = torch.load(MODELS / file, map_location="cpu", weights_only=True)
        if j == 0:
            normalize(x, state["mu"].numpy(), state["sd"].numpy())
            pack = prepare(x, files, None, device)
        net = Detector(dims).to(device)
        net.load_state_dict(state["state"])
        data.append(predict(net, pack, files))
    return record(p, k, np.mean(data, 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=specs())
    ap.add_argument("--seeds", type=int, nargs="+", default=[2203, 2207, 2213])
    ap.add_argument("--epochs", type=int, default=23)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    for name in a.names:
        fit(name, a.device, a.epochs, a.seeds, a.batch)
