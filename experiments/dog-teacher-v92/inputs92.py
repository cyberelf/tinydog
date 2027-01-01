"""File-level weak supervision and timed supervision with no copied window targets."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from audit90 import PART
from cache11 import CACHE
from choose90 import META
from clean14 import usable
from control19 import labels as play
from file91 import ready
from fit12 import boundaries
from learn13 import refs, truth
from lock72 import TAG
from rhythm23 import make
from targets import wins

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
TMP = Path("local92")
TASKS = ("canine", "cat", "pant", "bark", "voice")
TRAIN = ("room", "strong", "animal", "extra", "play", PART)
DEV = ("valid", "cal", "weak", TAG)


def clip_view(p, kind="rhythm"):
    def read(k):
        a = np.load(CACHE / p / (k + ".npy"), mmap_mode="r")
        return a.astype("f")

    # Log compression preserves faint activity. Keep natural duration, including silence.
    parts = [np.log(0.001 + read("yam")), np.log1p(read("yam_emb"))]
    if kind in ("rhythm", "full"):
        parts.append(make(p))
    if kind in ("bio", "full"):
        parts.extend([read("eat13_local"), read("aves13_local")])
    x = np.column_stack(parts).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("features")
    return x


def supervised(p):
    if p not in TRAIN:
        raise ValueError("training sources only")
    g, st = boundaries(p)
    n = np.bincount(g)
    y = np.full((len(g), len(TASKS)), -1, dtype="f")
    file = np.full((len(n), len(TASKS)), -1, dtype="f")
    weights = np.ones(len(n), dtype="f")
    if p == PART:
        ok, dog, group, cat = ready()
        items = json.loads(META.read_text())
        file[ok, 0] = dog
        file[ok, 1] = cat == "cat"
        file[ok, 3] = np.array(["Bark" in r["subtypes"] for r in items])[ok]
        file[ok, 4] = np.isin(cat, ["laugh", "child", "cry", "shout"])
        file[ok, 2] = np.where(dog, -1.0, 0.0)
        weights[ok] = np.bincount(group)[group] ** (-0.35)
        weights[ok] /= weights[ok].mean()
        weights[ok] *= np.where(dog, 1.55, 0.92)
        if np.any(y != -1):
            raise ValueError("weak clip target was spread")
    else:
        if p == "play":
            ok = np.ones(len(n), bool)
            if json.loads(
                (
                    ROOT.parent
                    / ("v19" if (ROOT.parent / "v19").exists() else "dog-teacher-v19")
                    / "results"
                    / "screen19.json"
                ).read_text()
            )["excluded"]:
                raise ValueError("overlap")
            for j, key in [(0, "broad"), (2, "pant"), (3, "bark"), (4, "human")]:
                y[:, j] = play(key)
        else:
            ok = usable(p)
            y[:, 0] = truth(p).astype("f")
            if p != "strong":
                from cache11 import index

                files = index(p)["files"]
                for j, key in [(1, "cat"), (2, "pant"), (3, "bark"), (4, "speech")]:
                    y[:, j] = np.concatenate(
                        [
                            wins(r[key], a[1])
                            for r, a in zip(refs(p), files, strict=True)
                        ]
                    )
                # Dog subtypes can be missing when the source only specified a parent.
                for j in (2, 3):
                    y[(y[:, 0] > 0) & (y[:, j] == 0), j] = -1.0
        file = np.maximum.reduceat(y, st, axis=0)
        if p != "play":
            # Some positive training clips have no overlapping complete window.
            # Do not teach their observed bags to be negatives or fabricate a window.
            unseen = truth(p, "dog") & (file[:, 0] == 0)
            file[unseen, 0] = -1.0
            if np.any((file[:, 0] > 0) & ~truth(p, "dog")):
                raise ValueError("unexpected timing")
        if p == "extra":
            weights *= np.where(file[:, 0] > 0, 1.0, 0.36)
        if p == "animal":
            weights *= 0.66
        if p == "play":
            weights *= 0.47
    return n, st, ok, y, file, weights


@dataclass
class Pack:
    x: np.ndarray
    n: np.ndarray
    start: np.ndarray
    y: np.ndarray | None = None
    cls: np.ndarray | None = None
    w: np.ndarray | None = None
    domain: np.ndarray | None = None


def build(p, kind):
    n, st, ok, y, f, w = supervised(p)
    x = clip_view(p, kind)
    if len(x) != n.sum():
        raise ValueError("grid")
    if p == PART:
        # Preserve complete weak clips. The two longest verified originals stay single bags.
        if np.any(y != -1):
            raise ValueError("invalid weak supervision")
    keep = np.repeat(ok, n)
    l = n[ok]
    labels = y[keep]
    x = x[keep]
    clips = f[ok]
    if p == "play":
        # Full sessions have timed labels. Split these at fixed intervals for batching.
        l = np.array([min(19, r - j) for r in l for j in range(0, r, 19)])
        clips = np.maximum.reduceat(labels, l.cumsum() - l, axis=0)
        ww = np.full(len(l), 0.47, dtype="f")
    else:
        ww = w[ok]
    if (clips[:, 0] < -1).any() or l.sum() != len(x):
        raise ValueError("labels")
    domains = np.full(len(l), TRAIN.index(p))
    return Pack(x, l, l.cumsum() - l, labels, clips, ww, domains)


def combine(packs):
    def cat(k):
        return np.concatenate([getattr(a, k) for a in packs])

    n = cat("n")
    return Pack(
        cat("x"), n, n.cumsum() - n, cat("y"), cat("cls"), cat("w"), cat("domain")
    )


def infer_pack(p, kind):
    # No eligibility flags or reference files are consulted at inference.
    g, st = boundaries(p)
    x = clip_view(p, kind)
    if len(g) != len(x):
        raise ValueError("alignment")
    return Pack(x, np.bincount(g), st)


def build_cache(p, kind):
    TMP.mkdir(exist_ok=True)
    k = TMP / (p + "_mask_" + kind + ".npz")
    if not k.exists():
        data = build(p, kind)
        np.savez(k, **vars(data))
    with np.load(k) as r:
        return Pack(**dict(r))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=TRAIN)
    ap.add_argument(
        "--kind", choices=["tag", "rhythm", "bio", "full"], default="rhythm"
    )
    a = ap.parse_args()
    for p in a.parts:
        d = build_cache(p, a.kind)
        print(
            p,
            d.x.shape,
            len(d.n),
            d.n.max(),
            int((d.cls[:, 0] > 0).sum()),
            int((d.cls[:, 0] < 0).sum()),
            int((d.y[:, 0] >= 0).sum()),
            flush=True,
        )
