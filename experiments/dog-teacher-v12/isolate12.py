"""Raw audio crops with no context outside each scored interval.
Half-second intervals are zero padded by ten milliseconds on each end
to match the 40 ms patch size, with no neighbouring audio leakage.
"""

import argparse
import time

import numpy as np
import torch
from backbone import Encoder, spectrum, transformer
from cache11 import CACHE, index, waves
from fit12 import boundaries
from halfgrid import counts, locations
from torch.nn import functional as F


def crop_batches(p, half, group):
    width = 8000 if half else 16000
    cache = []
    for _, x in waves(p):
        t = torch.from_numpy(x)
        if len(t) < 16000:
            t = F.pad(t, (0, 16000 - len(t)))
        q = t.unfold(0, width, 8000)
        for row in q:
            cache.append(row)
            if len(cache) == group:
                yield torch.stack(cache)
                cache = []
    if cache:
        yield torch.stack(cache)


class Crop:
    def __init__(self, key, device):
        self.enc = Encoder(key, device)

    @torch.inference_mode()
    def __call__(self, w, half):
        if half:
            w = F.pad(w, (160, 160))
        b, n = w.shape
        n //= 640
        key = self.enc.key
        v = self.enc.w
        image = spectrum(w, key).to(self.enc.device, self.enc.dtype)
        if key == "atst":
            m = (
                image[:, 0, :, : n * 4]
                .reshape(b, 64, n, 4)
                .transpose(1, 2)
                .reshape(b, n, 256)
            )
            k = "patch_embed.patch_embed."
            x = (
                F.linear(m, v[k + "weight"], v[k + "bias"])
                + v["pos_embed"][:, 1 : 1 + n]
            )
        elif key == "passt":
            y = image
            for j, s in enumerate((2, 1, 2), 1):
                k = f"conv_in_{j}."
                y = F.gelu(
                    F.conv2d(y, v[k + "weight"], v[k + "bias"], stride=s, padding=1)
                )
            y = y.reshape(b, 16, 128, -1)
            z = F.conv2d(
                y,
                v["patch_embed.proj.weight"],
                v["patch_embed.proj.bias"],
                padding=(0, 1),
            )[:, :, :, 1 : 1 + n]
            z = z + v["time_new_pos_embed"][:, :, :, :n] + v["freq_new_pos_embed"]
            head = torch.cat([v["cls_token"], v["dist_token"]], 1) + v["new_pos_embed"]
            x = torch.cat([head.expand(b, -1, -1), z[:, :, 0].transpose(1, 2)], 1)
        else:
            raise ValueError(key)
        z = transformer(x, v, key)[:, -n:]
        assert z.shape == (b, n, 788)
        y = z[:, :, 768:].float()
        peak = y.amax(1)
        avg = y.mean(1)
        outer = torch.maximum(y[:, :3].amax(1), y[:, -3:].amax(1))
        core = y[:, 3:-3].amax(1)
        return (
            torch.cat([peak, avg, core, outer, z[:, :, :768].float().mean(1)], -1)
            .cpu()
            .numpy()
        )


def cache(p, model, half):
    prefix = "local12_" + model.enc.key + ("_short" if half else "_long")
    path = CACHE / p / (prefix + ".npy")
    if path.is_file():
        return
    start = time.time()
    bs = 128 if half else 72
    x = np.row_stack([model(t, half) for t in crop_batches(p, half, bs)])
    nb = counts(index(p)["files"])
    n = int(nb.sum() - (0 if half else len(nb)))
    if len(x) != n or not np.isfinite(x).all():
        raise ValueError((p, prefix, x.shape, n))
    target = path.with_suffix(".part")
    with target.open("wb") as g:
        np.save(g, x.astype("f2"))
    target.replace(path)
    print(
        p,
        prefix,
        x.shape,
        round(time.time() - start, 1),
        time.strftime("%T"),
        flush=True,
    )


def summary(p, keys=("atst", "passt")):
    g, t = locations(counts(index(p)["files"]))
    i = np.flatnonzero(g[1:] == g[:-1])
    assert np.array_equal(g[i], boundaries(p)[0])
    before = np.maximum(0, i - 1)
    after = np.minimum(len(g) - 1, i + 2)
    before = np.where(g[before] == g[i], before, i)
    after = np.where(g[after] == g[i], after, i + 1)
    cols = []
    for key in keys:
        a, b = [
            np.load(CACHE / p / ("local12_" + key + "_" + tag + ".npy"), mmap_mode="r")[
                :, :80
            ].astype("f")
            for tag in ("short", "long")
        ]
        peak = np.maximum(a[i, :20], a[i + 1, :20])
        border = np.maximum(a[before, :20], a[after, :20])
        cols.extend([a[i], a[i + 1], b, peak, peak - border, peak - b[:, :20]])
    out = np.column_stack(cols)
    assert len(out) == len(i) and np.isfinite(out).all()
    np.save(CACHE / p / ("isolate12_" + "_".join(keys) + ".npy"), out)
    return out


def extract(parts, keys, device):
    for k in keys:
        net = Crop(k, device)
        for p in parts:
            for half in (True, False):
                cache(p, net, half)
            summary(p, [k])
        del net
        if device == "mps":
            torch.mps.empty_cache()
    if len(keys) > 1:
        for p in parts:
            summary(p, keys)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--keys", nargs="+", default=["atst", "passt"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    extract(args.parts, args.keys, args.device)
