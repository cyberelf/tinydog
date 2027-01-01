"""Training on recording sequences. Never consult validation to select an epoch."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dataset97 import PANELS, Samples, n_windows, train_batches
from grid97 import DEV, MODELS, RES, TMP
from learning import save
from project97 import D

from local97 import Timeline, error

SEEDS = (9703, 9719)
RECIPE = {
    "b_text": (("strong",), "text", "basic"),
    "b_output": (("strong",), "output", "basic"),
    "b_depth": (("strong",), "depth", "basic"),
    "b_all": (("strong",), "all", "basic"),
    "b_edge": (("strong",), "all", "boundaries"),
    "b_hard": (("strong",), "all", "contrast"),
    "w_text": (("room",), "text", "basic"),
    "w_all": (("room",), "all", "basic"),
    "w_edge": (("room",), "all", "boundaries"),
    "w_hard": (("room",), "all", "contrast"),
    "w_extra": (("room", "animal", "extra"), "all", "basic"),
    "w_extra_edge": (("room", "animal", "extra"), "all", "boundaries"),
    "w_transfer": (("room", "strong"), "all", "basic"),
    "b_transfer": (("strong", "room"), "all", "contrast"),
}


@dataclass(frozen=True)
class Setup:
    models: Path
    results: Path
    cache: Path
    recipe: dict
    panels: dict
    width: int

    def data(self, part, kind, train):
        return Samples(part, kind, train, self.cache, self.panels, self.width)


DEFAULT = Setup(MODELS, RES, TMP, RECIPE, PANELS, D)


def file(k, seed, cfg=DEFAULT):
    return cfg.models / f"{k}_{seed}.pt"


def network(k, cfg=DEFAULT):
    width = len(range(cfg.width)[cfg.panels[cfg.recipe[k][1]]])
    return Timeline(width)


def get(k, seed, cfg=DEFAULT):
    model = network(k, cfg)
    model.load_state_dict(
        torch.load(file(k, seed, cfg), map_location="cpu", weights_only=True),
        strict=True,
    )
    return model.eval()


def fit(k, seed, train, epochs, cfg=DEFAULT):
    key = f"{k}_{seed}"
    dest = file(k, seed, cfg)
    if dest.exists():
        if not (cfg.results / (key + ".json")).exists():
            raise ValueError("missing report")
        import json

        if (
            len(json.loads((cfg.results / (key + ".json")).read_text())["loss"])
            != epochs
        ):
            raise ValueError("different epoch count")
        return
    cfg.models.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(k, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0019, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=0.00015
    )
    avg = torch.optim.swa_utils.AveragedModel(model)
    losses = []
    t = time.time()
    print(
        k,
        seed,
        "begin",
        sum(len(d.use) for d in train),
        time.strftime("%T"),
        flush=True,
    )
    for e in range(epochs):
        epoch = []
        model.train()
        for d, ids in train_batches(train, rng):
            x, ns, y = d.pack(ids)
            opt.zero_grad(set_to_none=True)
            z = model(x, ns)
            val = error(z, ns, y, cfg.recipe[k][2])
            if d.part in ("animal", "extra"):
                val = val * (0.78 if d.part == "animal" else 0.45)
            if k.endswith("_transfer") and d.part != cfg.recipe[k][0][0]:
                val = val * 0.45
            val.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
            epoch.append(float(val.detach()))
        sched.step()
        if e >= epochs - 6:
            avg.update_parameters(model)
        losses.append(float(np.mean(epoch)))
        print(
            k,
            seed,
            e + 1,
            round(losses[-1], 6),
            round(time.time() - t, 2),
            time.strftime("%T"),
            flush=True,
        )
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite training")
    net = avg.module.eval()
    meta = dict(
        recipe=cfg.recipe[k],
        seed=seed,
        loss=losses,
        averaged_epochs=int(avg.n_averaged),
        files={d.part: len(d.use) for d in train},
        parameters=sum(x.numel() for x in net.parameters()),
    )
    save(meta, cfg.results / (key + ".json"))
    staged = dest.with_suffix(".stage")
    torch.save(net.state_dict(), staged)
    staged.replace(dest)


@torch.inference_mode()
def predict(net, d):
    counts = n_windows(d.ns)
    st = counts.cumsum() - counts
    out = np.zeros((counts.sum(), 3), "f")
    scene = np.zeros(len(counts), "f")
    values = np.zeros((d.ptr[-1] * 2, 5), "f")
    done = np.zeros(len(counts), int)
    for ids in d.batches():
        x, ns, _ = d.pack(ids)
        frame, clip, direct, peak, union = net(x, ns)
        w = torch.stack([direct, peak, union], 2)[:, ::5].numpy()
        for j, i in enumerate(ids):
            s = st[i]
            n = counts[i]
            a, b = 2 * d.ptr[i : i + 2]
            out[s : s + n] = w[j, :n]
            scene[i] = clip[j].item()
            values[a:b] = frame[j, : b - a].numpy()
            done[i] += 1
    if not (done == 1).all() or not all(
        np.isfinite(u).all() for u in (scene, out, values)
    ):
        raise ValueError("output mismatch")
    return dict(windows=out, scene=scene, frames=values)


def run(key, parts, epochs, seeds=SEEDS, cfg=DEFAULT):
    src, kind, _ = cfg.recipe[key]
    if not all(file(key, seed, cfg).exists() for seed in seeds):
        train = [cfg.data(p, kind, True) for p in src]
        for seed in seeds:
            fit(key, seed, train, epochs, cfg)
        del train
    for p in parts:
        d = cfg.data(p, kind, False)
        for seed in seeds:
            dest = cfg.cache / f"{key}_{seed}_{p}.npz"
            if dest.is_file():
                continue
            y = predict(get(key, seed, cfg), d)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, **y)
            tmp.replace(dest)
            print(key, p, seed, len(y["windows"]), time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", choices=RECIPE)
    ap.add_argument("--parts", nargs="+", choices=DEV, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=16)
    a = ap.parse_args()
    if a.epochs < 6:
        raise ValueError("insufficient averaging")
    torch.set_num_threads(a.threads)
    for k in a.models:
        run(k, a.parts, a.epochs)
