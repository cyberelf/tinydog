"""No development recording, duplicated source or unscored file enters normalization."""

import argparse
import json
import math
import time
import numpy as np
import torch
from cache11 import CACHE, index
from clean14 import usable
from data17 import labels, windows, make_features, ALLOWED
from dense11 import normalize
from fit12 import boundaries
from learn13 import truth
from learning import stats, display, save
from network17 import Clock, objective
from strata17 import MODELS, RES
from targets import wins


def configs():
    out = {}

    def add(key, parts, epochs=11, **kw):
        out[key] = dict(key=key, parts=parts, epochs=epochs, **kw)

    joint = ["strong", "room", "animal", "extra"]
    add("joint17", joint)
    add("tags17", joint, net=dict(use_raw=False))
    add("edge17", joint, loss=dict(edge=1.4, aux=0.11))
    add("dist17", joint, near=0.2, loss=dict(focus=0.32))
    add("voice17", ["strong"], epochs=18)
    add("home17", ["room", "animal", "extra"], epochs=11)
    return out


def feature(p, cfg):
    x = make_features(p)
    return x


def dataset(cfg):
    parts = cfg["parts"]
    if any(p not in ALLOWED for p in parts):
        raise ValueError("training only")
    chunks = []
    data = {}
    total = 0
    sums = 0.0
    squares = 0.0
    for p in parts:
        x = feature(p, cfg)
        y = labels(p)
        use = usable(p)
        present = truth(p, "dog")
        data[p] = (x, y)
        s = {
            "room": 1.4,
            "strong": 1.25,
            "animal": 0.79,
            "extra": 0.32,
            "background": 0.4,
        }[p]
        for i, a, n, l, r in windows(p):
            if not use[i]:
                continue
            w = s * (cfg.get("near", 1.0) if not present[i] else 1.0)
            chunks.append((p, a, n, l, r, w, float(p == "strong")))
            val = x[a + l : a + r].astype("f")
            total += len(val)
            sums = sums + val.sum(0, dtype="d")
            squares = squares + np.square(val).sum(0, dtype="d")
    mu = sums / total
    std = np.sqrt(np.maximum(squares / total - mu**2, 0.0004))
    assert np.isfinite(mu).all() and np.isfinite(std).all()
    return data, chunks, mu.astype("f"), std.astype("f")


def batch(chunks, data, mu, sig, device):
    x = np.zeros((len(chunks), 250, len(mu)), "f")
    y = np.zeros((len(chunks), 500, 15), "f")
    w = np.zeros((len(chunks), 500, 1), "f")
    mask = np.zeros((len(chunks), 250), "f")
    dom = np.zeros((len(chunks), 1, 1), "f")
    for j, (p, a, n, l, r, wt, voc) in enumerate(chunks):
        u, t = data[p]
        x[j, :n] = u[a : a + n]
        y[j, : 2 * n] = t[a : a + n].reshape(-1, 15)
        mask[j, :n] = 1.0
        w[j, 2 * l : 2 * r] = wt
        dom[j] = voc
    normalize(x.reshape(-1, len(mu)), mu, sig)
    return [torch.from_numpy(k).to(device) for k in (x, mask, y, w, dom)]


@torch.inference_mode()
def predict(model, mu, sig, part, cfg, device, bs=48, policy=None):
    data = feature(part, cfg)
    rows = list(windows(part))
    result = np.zeros((len(data) * 2, 4), "f")
    done = np.zeros(len(data), bool)
    if policy is None:
        policy = int(part in ("valid", "strong", "test"))
    model.eval()
    for b in range(0, len(rows), bs):
        sub = rows[b : b + bs]
        x = np.zeros((len(sub), 250, len(mu)), "f")
        m = np.zeros((len(sub), 250), "f")
        for j, (_, a, n, l, r) in enumerate(sub):
            x[j, :n] = data[a : a + n]
            m[j, :n] = 1.0
        normalize(x.reshape(-1, len(mu)), mu, sig)
        z = (
            model(torch.from_numpy(x).to(device), torch.from_numpy(m).to(device))[
                :, :, policy, :4
            ]
            .cpu()
            .numpy()
        )
        for j, (_, a, n, l, r) in enumerate(sub):
            if done[a + l : a + r].any():
                raise ValueError("repeated frames")
            done[a + l : a + r] = True
            result[2 * (a + l) : 2 * (a + r)] = z[j, 2 * l : 2 * r]
    if not done.all() or not np.isfinite(result).all():
        raise ValueError("invalid coverage")
    bank = []
    for _, n, a, b in index(part)["files"]:
        k = np.arange(len(wins([], n))) * 25 + 2 * a
        nxt = np.minimum(k + 25, 2 * b - 1)
        period = result[k, 3]
        halves = np.maximum(result[k, 2], result[nxt, 2])
        short = result[np.minimum(k[:, None] + np.arange(0, 50, 5), 2 * b - 1), 1].max(
            1
        )
        frame = result[np.minimum(k[:, None] + np.arange(50), 2 * b - 1), 0].max(1)
        bank.append(np.column_stack([period, halves, short, frame]))
    return np.concatenate(bank)


def collapse(z):
    return z @ np.array([0.65, 0.23, 0.08, 0.04], "f")


def measure(p, z):
    use = usable(p)[boundaries(p)[0]]
    return stats(collapse(z)[use], truth(p)[use])


def train(cfg, seed, device="mps", bs=48):
    key = cfg["key"] + "_" + str(seed)
    path = RES / (key + ".json")
    if path.exists():
        if json.loads(path.read_text())["cfg"] != cfg:
            raise ValueError("recipe mismatch")
        return
    print(key, cfg, device, time.strftime("%T"), flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, chunks, m, s = dataset(cfg)
    dev = ["valid"] * ("strong" in cfg["parts"]) + ["cal"] * ("room" in cfg["parts"])
    model = Clock(**cfg.get("net", {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.035)
    epochs = cfg["epochs"]
    steps = math.ceil(len(chunks) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0023,
        total_steps=steps * epochs,
        pct_start=0.14,
        cycle_momentum=False,
    )
    print(
        len(chunks),
        "strips",
        steps,
        "batches",
        sum(p.numel() for p in model.parameters()),
        "parameters",
        time.strftime("%T"),
        flush=True,
    )
    log = {}
    preds = {p: [] for p in dev}
    snapshots = sorted({max(1, round(epochs * f)) for f in (0.65, 0.83, 1.0)})
    for e in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(chunks)).tolist()
        t = time.time()
        total = []
        for start in range(0, len(chunks), bs):
            x, mask, y, w, dom = batch(
                [chunks[i] for i in order[start : start + bs]], data, m, s, device
            )
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x, mask), y, w, dom, **cfg.get("loss", {}))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            total.append(loss.detach())
            if e == 1 and start == 0:
                print(
                    "first",
                    float(loss.detach().cpu()),
                    round(time.time() - t, 2),
                    flush=True,
                )
        score = float(torch.stack(total).mean().cpu())
        if not np.isfinite(score):
            raise ValueError("bad loss")
        print(
            key,
            e,
            "loss",
            round(score, 5),
            "seconds",
            round(time.time() - t, 1),
            time.strftime("%T"),
            flush=True,
        )
        metrics = {}
        if e in snapshots or e in (1, 3):
            for p in dev:
                z = predict(model, m, s, p, cfg, device)
                metrics[p] = measure(p, z)
                display(p + " " + str(e), metrics[p])
                if e in snapshots:
                    preds[p].append(z)
        log[e] = dict(loss=score, metrics=metrics)
        if e in snapshots:
            torch.save(
                dict(
                    model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    mu=torch.from_numpy(m),
                    sig=torch.from_numpy(s),
                ),
                MODELS / (key + "_" + str(e) + ".pt"),
            )
    data.clear()
    final = {}
    for p in dev:
        z = np.mean(preds[p], 0)
        np.save(CACHE / p / (key + ".npy"), collapse(z))
        np.save(CACHE / p / (key + "_views.npy"), z)
        final[p] = measure(p, z)
        display(key + " " + p, final[p])
    save(
        dict(cfg=cfg, seed=seed, bs=bs, epochs=log, snapshots=snapshots, metrics=final),
        path,
    )
    if "cal" in dev:
        apply("weak", key, device)


def apply(p, key, device="mps", policy=None):
    obj = json.loads((RES / (key + ".json")).read_text())
    cfg = obj["cfg"]
    model = Clock(**cfg.get("net", {})).to(device)
    preds = []
    for e in obj["snapshots"]:
        data = torch.load(
            MODELS / (key + "_" + str(e) + ".pt"), map_location="cpu", weights_only=True
        )
        model.load_state_dict(data["model"])
        preds.append(
            predict(
                model,
                data["mu"].numpy(),
                data["sig"].numpy(),
                p,
                cfg,
                device,
                policy=policy,
            )
        )
    z = np.mean(preds, 0)
    out = key if policy is None else key + "_domain" + str(policy)
    np.save(CACHE / p / (out + ".npy"), collapse(z))
    np.save(CACHE / p / (out + "_views.npy"), z)
    return collapse(z)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", choices=configs(), nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1703])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--bs", type=int, default=48)
    a = ap.parse_args()
    torch.set_num_threads(2)
    for seed in a.seeds:
        for k in a.keys:
            train(configs()[k], seed, a.device, a.bs)
