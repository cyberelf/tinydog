"""Control for the new timing loss using the older V17 and V18 representations."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE
from clean14 import usable
from coarse21 import cues
from encode93 import layout93
from grid97 import TRAIN
from learning import save
from train97 import Setup, run

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local98")
DEV = ("valid", "cal", "weak")
RECIPES = {}
for name, src in [
    ("b", ("strong",)),
    ("w", ("room",)),
    ("w_more", ("room", "animal", "extra")),
]:
    for label, panel, style in [
        ("all", "full", "basic"),
        ("edge", "full", "boundaries"),
        ("hard", "full", "contrast"),
        ("scores", "scores", "basic"),
        ("fine", "fine", "basic"),
    ]:
        RECIPES[name + "_" + label] = (src, panel, style)


def read(p):
    def table(k):
        return np.load(CACHE / p / (k + ".npy"), mmap_mode="r")

    return [table(k) for k in ("views17", "eff18", "repeat18")]


def assemble(tables, index):
    x, e, r = [a[index].astype("f") for a in tables]
    summary, flat = cues(x, e, r)
    # First block uses only the semantic scores. Keep the transient and periodicity
    # inputs of the next block at their native per-frame offsets.
    z = np.column_stack([summary, flat, x[:, 252:428]]).astype("f")
    if not np.isfinite(z).all():
        raise ValueError("unstable observations")
    return z, flat.shape[1] + summary.shape[1]


def fit():
    rng = np.random.default_rng(9801)
    samples = []
    for p in ("strong", "room"):
        n, f, _ = layout93(p)
        use = usable(p, strict=True)
        choices = np.concatenate(
            [
                rng.choice(np.arange(a, b), min(6, b - a), replace=False)
                for ok, a, b in zip(use, f[:-1], f[1:], strict=True)
                if ok
            ]
        )
        x, u = assemble(read(p), np.sort(choices))
        samples.append(x)
    z = np.concatenate(samples)
    mu = z.mean(0, dtype="d").astype("f")
    sd = z.std(0, dtype="d").astype("f").clip(1.0e-5)
    MODELS.mkdir(exist_ok=True)
    np.savez(MODELS / "stats.npz", mu=mu, sd=sd, split=u)
    stats = dict(samples=list(map(len, samples)), width=len(mu), scores=u)
    save(stats, RES / "stats98.json")
    print(stats, flush=True)


def setup():
    with np.load(MODELS / "stats.npz") as d:
        u = int(d["split"])
        width = len(d["mu"])
    return Setup(
        MODELS,
        RES,
        TMP,
        RECIPES,
        dict(full=slice(None), scores=slice(0, u), fine=slice(u, width)),
        width,
    )


def collect(p):
    path = TMP / f"{p}.npy"
    if path.exists():
        return
    TMP.mkdir(exist_ok=True)
    n, f, _ = layout93(p)
    tables = read(p)
    if any(len(x) != f[-1] for x in tables):
        raise ValueError("synchronization")
    with np.load(MODELS / "stats.npz") as d:
        mu, sd = d["mu"], d["sd"]
    buf = path.with_suffix(".part.npy")
    z = np.lib.format.open_memmap(
        buf, mode="w+", dtype="f2", shape=(int(f[-1]), len(mu))
    )
    for a in range(0, len(z), 6144):
        sl = slice(a, min(a + 6144, len(z)))
        h, _ = assemble(tables, sl)
        z[sl] = ((h - mu) / sd).clip(-6, 6)
    z.flush()
    del z
    buf.replace(path)
    print("cached", p, len(n), f[-1], time.strftime("%T"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--parts", nargs="+", choices=TRAIN + DEV, required=True)
    ap.add_argument("--models", nargs="+", choices=RECIPES, default=[])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.fit:
        fit()
    for p in a.parts:
        collect(p)
    for k in a.models:
        run(k, [p for p in a.parts if p in DEV], a.epochs, cfg=setup())
