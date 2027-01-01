"""Fit on complete training recordings, score a causal model on development streams."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import time
from copy import deepcopy

import torch
import numpy as np
from causal104 import TMP, MODELS, RES, Net, Stream, check, raw, loss
from rolling103 import DEV
from score103 import grade, development

SEEDS = (10403, 10427)
TARGETS = {
    "voice": ("strong",),
    "room": ("room",),
    "mixed": ("strong", "room"),
    "more": ("room", "animal", "extra"),
}
STYLES = ("frame", "full", "early", "focus")


@dataclass
class Setup:
    cache: Path
    models: Path
    results: Path
    reader: object
    width: int = 80


DEFAULT = Setup(TMP, MODELS, RES, raw)


def save(d, path):
    path.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def fit(streams, style, seed, name, epochs, cfg):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    vectors = torch.cat([d.fit(rng) for d in streams])
    m = vectors.mean(0)
    s = vectors.std(0).clamp_min(0.05)
    net = Net(m, s, style, cfg.width)
    del vectors
    average = deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.024)
    steps = []
    t = time.time()
    inc = 0
    for e in range(epochs):
        net.train()
        scale = min(1, (e + 1) / 2) * (
            0.17 + 0.83 * np.cos(e / (epochs - 1) * np.pi * 0.5) ** 2
        )
        opt.param_groups[0]["lr"] = scale * 0.0019
        batches = [(d, ids) for d in streams for ids in d.batches(rng)]
        rng.shuffle(batches)
        errors = []
        for d, ids in batches:
            x, mask, y = d.take(ids)
            z = net(x)
            a = loss(z, y, mask, style)
            opt.zero_grad(set_to_none=True)
            a.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            errors.append(float(a.detach()))
        if e >= epochs - 5:
            inc += 1
            with torch.no_grad():
                for a, b in zip(average.parameters(), net.parameters(), strict=True):
                    a.lerp_(b, 1.0 / inc)
        steps.append(float(np.mean(errors)))
        print(
            name,
            seed,
            e + 1,
            round(steps[-1], 6),
            round(time.time() - t, 2),
            time.strftime("%T"),
            flush=True,
        )
    checks = check(average)
    dst = cfg.models / f"{name}_{seed}.pt"
    temp = dst.with_suffix(".part.pt")
    torch.save(average.state_dict(), temp)
    temp.replace(dst)
    save(
        dict(
            training={d.part: int(len(d.ids)) for d in streams},
            style=style,
            seed=seed,
            epochs=epochs,
            history=steps,
            parameters=sum(p.numel() for p in average.parameters()),
            causality=checks,
        ),
        cfg.results / f"{name}_{seed}.json",
    )


def read_model(name, seed, cfg):
    data = torch.load(
        cfg.models / f"{name}_{seed}.pt", map_location="cpu", weights_only=True
    )
    net = Net(data["mu"], data["scale"], name.split("_")[-1], cfg.width)
    net.load_state_dict(data)
    net.eval()
    check(net)
    return net


@torch.inference_mode()
def predict(net, d):
    out = np.full((len(d.x), 6), np.nan, dtype="f")
    for ids in d.batches():
        x, mask, _ = d.take(ids)
        y = net(x).numpy()
        for i, a in enumerate(ids):
            out[d.s[a] : d.s[a] + d.c[a]] = y[i, : d.c[a]]
    if not np.isfinite(out).all():
        raise ValueError("missing predictions")
    return out


def scores(u):
    frame, recent, context, bark, onset, first = u.T
    focus = 0.22 * frame + 0.35 * recent + 0.25 * bark + 0.18 * onset
    return dict(
        onset=onset,
        active=recent,
        wide=context,
        both=0.45 * recent + 0.30 * bark + 0.25 * first,
        fast=focus,
        confirm=0.45 * focus + 0.25 * context + 0.30 * first,
        call=bark,
        start=0.6 * onset + 0.4 * first,
    )


def evaluate(cfg, names, seeds, part, title):
    d, prob, _ = development(part)
    current = Stream(part, cfg.reader)
    if not np.array_equal(d.n, current.n):
        raise ValueError("file order")
    vals = {}
    for k in names:
        vals[k] = np.mean(
            [predict(read_model(k, seed, cfg), current) for seed in seeds], 0
        )
    if len(names) > 1:
        vals["average"] = np.mean(list(vals.values()), 0)
    np.savez(cfg.cache / f"{title}_{part}_raw.npz", **vals)
    results = {k + "_" + v: z for k, u in vals.items() for v, z in scores(u).items()}
    return grade(d, results, title, cfg.results, cfg.cache)


def main(cfg=DEFAULT):
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=TARGETS)
    ap.add_argument("styles", nargs="+", choices=STYLES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--parts", nargs="+", choices=DEV)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--title")
    ap.add_argument("--mode", choices=["train", "grade", "all"], default="all")
    args = ap.parse_args()
    if len(set(args.styles)) != len(args.styles) or args.epochs < 5:
        raise ValueError("options")
    for root in (cfg.cache, cfg.models, cfg.results):
        root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    names = [args.target + "_" + k for k in args.styles]
    if args.mode != "grade":
        streams = [Stream(p, cfg.reader, True) for p in TARGETS[args.target]]
        for k, style in zip(names, args.styles, strict=True):
            for seed in args.seeds:
                path = cfg.models / f"{k}_{seed}.pt"
                if not path.is_file():
                    fit(streams, style, seed, k, args.epochs, cfg)
                else:
                    params = json.loads((cfg.results / f"{k}_{seed}.json").read_text())
                    if params["epochs"] != args.epochs:
                        raise ValueError("different training schedule")
        del streams
    if args.mode != "train":
        if not args.parts or not args.title or not args.title.isalnum():
            raise ValueError("scoring configuration")
        for p in args.parts:
            evaluate(cfg, names, args.seeds, p, args.title)


if __name__ == "__main__":
    main()
