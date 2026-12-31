"""Audio-only AVES2 classifier and localized auxiliary evidence.
The original BEATs classifier is trained on the mean across tokens. Scores
on 160 ms slices and subclips below are exploratory and separately evaluated.
https://huggingface.co/EarthSpeciesProject/esp-aves2-sl-beats-all
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from audio4 import digest
from cache11 import CACHE, index
from canine import beats_pack
from halfgrid import pooling
from learn13 import load, truth
from learning import display, stats
from safetensors.torch import load_file
from scene11 import summarize
from specialist import beats, beats_mel, subset
from tables11 import clip_features, context_features, dense_features, layout
from torch.nn import functional as F

REPO = "EarthSpeciesProject/esp-aves2-sl-beats-all"
REV = "054a6466cfc8caa5dfa079578f013689bbf751c2"
FILE = "esp-aves2-sl-beats-all.safetensors"
SHA = "25dc242853822de6e35228b22c285886162b5f787d162280e0277c010a510e91"
LABEL_SHA = "91501bb7facd60c4bc9e2b74f48c0d243facef7ebc59b98712010eda92cbc077"
NAMES = [
    "Dog",
    "Bark",
    "Growling",
    "Canis familiaris",
    "Bow-wow",
    "Pant",
    "Whimper (dog)",
    "Yip",
    "Howl",
    "Cat",
    "Felis catus",
    "Purr",
    "Caterwaul",
    "Hiss",
    "Meow",
    "Speech",
    "Breathing",
    "Shout",
    "Animal",
    "Baby cry, infant cry",
    "Water",
    "Pig",
    "Bird",
    "Squeak",
    "Screaming",
    "Canidae, dogs, wolves",
    "Canis lupus",
    "Domestic animals, pets",
    "Crying, sobbing",
    "Laughter",
    "Child speech, kid speaking",
    "Whistling",
    "Snoring",
    "Snort",
    "Sniff",
    "Cough",
    "Sneeze",
    "Rattle",
    "Roaring cats (lions, tigers)",
    "Bellow",
    "Moo",
    "Sheep",
    "Horse",
    "Goat",
    "Chicken, rooster",
    "Crow",
    "Chirp, tweet",
    "Squawk",
    "Hoot",
    "Frog",
    "Insect",
    "Toot",
    "Mouse",
    "Duck",
    "Wail, moan",
    "Babbling",
    "Yell",
]
IDS = [
    3758,
    1229,
    4947,
    1825,
    1402,
    8230,
    12497,
    12580,
    5379,
    1957,
    4427,
    10053,
    1963,
    5349,
    6861,
    11027,
    1452,
    10887,
    599,
    1197,
    12487,
    9046,
    1319,
    11173,
    10708,
    1823,
    1827,
    3760,
    3221,
    6010,
    2268,
    12502,
    10995,
    10996,
    10994,
    3101,
    10992,
    10281,
    10452,
    1309,
    7130,
    10874,
    5376,
    4850,
    2266,
    3214,
    2285,
    11172,
    5355,
    4550,
    5684,
    11938,
    7158,
    3839,
    12485,
    1196,
    12577,
]


class Aves:
    def __init__(self, folder, device):
        path = Path(folder) / FILE
        if digest(path) != SHA:
            raise ValueError("invalid AVES checkpoint")
        full = load_file(str(path))
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.w, self.bias = beats_pack(subset(full, "backbone."), device, self.dtype)
        self.proj = full["classifier.weight"][IDS].float()
        self.offset = full["classifier.bias"][IDS].float()

    @torch.inference_mode()
    def __call__(self, waves):
        x = beats_mel(waves).to(self.device, self.dtype)
        z = beats(x, self.w, self.bias)
        embeddings = z.reshape(len(z), 62, 8, 768).float().mean(2).cpu()
        projected = F.linear(embeddings, self.proj, self.offset)
        return torch.cat([embeddings, projected], 2).numpy()


def encode(p, net, batch=6):
    base = CACHE / p
    meta = index(p)
    f = base / "aves13.bin"
    n = len(meta["chunks"])
    size = 62 * (768 + len(IDS)) * 2
    if f.is_file():
        assert f.stat().st_size == size * n
        return
    x = np.memmap(base / "pcm.bin", mode="c", dtype="f", shape=(n, 160000))
    tmp = f.with_suffix(".partial")
    done = tmp.stat().st_size // size if tmp.exists() else 0
    t = time.time()
    with tmp.open("ab") as out:
        out.truncate(done * size)
        for i in range(done, n, batch):
            z = net(x[i : i + batch])
            if not np.isfinite(z).all():
                raise ValueError((p, i))
            z.astype("f2").tofile(out)
            if i % (batch * 50) == 0:
                print(p, i, n, time.strftime("%T"), flush=True)
    assert tmp.stat().st_size == n * size
    tmp.replace(f)
    print("aves13", p, round(time.time() - t, 1), time.strftime("%T"), flush=True)


def memory(p):
    return np.memmap(CACHE / p / "aves13.bin", mode="r", dtype="f2").reshape(
        -1, 62, 768 + len(IDS)
    )


def frames(p, embed=False):
    m = index(p)
    q = memory(p)
    arr = q[:, :, :768] if embed else q[:, :, 768:]
    idx = (np.arange(250, dtype="f") + 0.5) / 4 - 0.5
    a = np.floor(idx).astype(int)
    f = (idx - a)[:, None].astype("f")
    z = np.empty((m["files"][-1][-1], arr.shape[2]), dtype="f2" if embed else "f")
    for block, (l, r, i, j) in enumerate(m["chunks"]):
        b = a[i:j]
        h = f[i:j]
        z[l:r] = (
            arr[block, b.clip(0, 61)] * (1 - h) + arr[block, (b + 1).clip(0, 61)] * h
        )
    return z


def grid(p):
    base = CACHE / p
    if (base / "aves13_local.npy").exists():
        return
    m = index(p)
    files = m["files"]
    g, l, r = layout(files)
    blocks = np.array(m["chunks"])[:, :2]
    starts = np.searchsorted(blocks[:, 0], [v[2] for v in files])
    assert np.array_equal(blocks[starts, 0], [v[2] for v in files])
    raw = memory(p).mean(1, dtype="f")
    sizes = (blocks[:, 1] - blocks[:, 0])[:, None].astype("f")
    mean = np.add.reduceat(raw * sizes, starts, axis=0) / np.add.reduceat(
        sizes, starts, axis=0
    )
    high = np.maximum.reduceat(raw[:, 768:], starts, axis=0)
    np.save(base / "aves13_cls.npy", mean[:, :768])
    tag = frames(p)
    h = dense_features(tag, files)
    n = len(IDS)
    scene = np.column_stack([mean[:, 768:], high, summarize(h[:, : 2 * n], g)])
    np.save(base / "aves13_scene.npy", scene)
    k = np.searchsorted(blocks[:, 1], np.minimum(l + 12, r - 1), side="right")
    cue = h[:, [0, 1, 2, 3, 5, 6, 8, 9, 10, 15, 16, 24, 25]]
    local = np.column_stack(
        [
            h,
            raw[k, 768:],
            h[:, :n] - raw[k, 768:],
            context_features(cue, g),
            clip_features(cue, g),
        ]
    )
    np.save(base / "aves13_half.npy", pooling(files, tag))
    if not np.isfinite(local).all():
        raise ValueError(p)
    np.save(base / "aves13_local.npy", local.astype("f"))


def diagnostic(p):
    v = load(p, "aves13_scene")
    for k in (0, 3):
        display(p + " " + NAMES[k], stats(v[:, k], truth(p, "dog")))
    if p != "weak":
        t = load(p, "aves13_local")
        display(p + " local", stats(t[:, :9].max(1), truth(p)))


def extract(parts, assets, device, batch=6):
    net = None
    for p in parts:
        if not (CACHE / p / "aves13.bin").exists():
            if net is None:
                net = Aves(assets, device)
            encode(p, net, batch)
        grid(p)
        if p in ("cal", "valid", "weak", "animaldev"):
            diagnostic(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    extract(a.parts, a.assets, a.device, a.batch)
