"""Build aligned frame and window caches from audio only; compatible with V10."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from audio4 import chunks
from backbone import Encoder
from frames import BLOCK, CACHE, HOP, SR, make_pcm
from mobile import MultiScale
from semantic import Semantic, windowed
from specialist import Specialist

BB = ("cp_atst", "cp_passt", "cp_beats", "atst", "passt", "mn10", "mn40", "yam")
MOB_IDS = [*range(72, 86), 41, 43, 45, 46, 0]


def index(part):
    return json.loads((CACHE / part / "manifest.json").read_text())


def waves(part, pcm=None):
    # Reconstruct the source signal from retained (nonoverlapping) feature spans.
    m = index(part)
    if pcm is None:
        pcm = np.memmap(CACHE / part / "pcm.bin", dtype="f", mode="r").reshape(
            -1, BLOCK * HOP
        )
    pos = 0
    for path, n, i, j in m["files"]:
        pieces = []
        while pos < len(pcm) and m["chunks"][pos][0] < j:
            a, b, l, r = m["chunks"][pos]
            pieces.append(pcm[pos, l * HOP : r * HOP])
            pos += 1
        w = np.concatenate(pieces)[:n]
        assert len(w) == n
        yield path, w
    assert pos == len(pcm)


def align_tag(a):
    a = a[:, :, -20:].astype("f")
    t = (np.arange(BLOCK) + 0.5) * 0.04
    return np.stack(
        [a[:, (t >= s) & (t < s + 1)].max(1) for s in np.arange(19) * 0.5], 1
    )


def align_mobile(y, net):
    centers = (torch.arange(19) * 0.5 + 0.5)[:, None]
    t = torch.arange(y.size(1))[None, :] * 0.32
    kernels = []
    for width in (0.45, 0.95):
        a = torch.exp(-0.5 * ((centers - t) / width).square())
        kernels.append(a / a.sum(1, keepdims=True))
    kernels.append(torch.full_like(a, 1 / y.size(1)))
    z = net.classify(torch.cat(kernels).to(y.device) @ y).cpu()[:, :, MOB_IDS]
    return z.reshape(len(y), 3, 19, -1).transpose(1, 2).numpy()


def interp(y):
    return (
        F.interpolate(y.transpose(1, 2), size=BLOCK, mode="linear", align_corners=False)
        .transpose(1, 2)
        .numpy()
    )


@torch.inference_mode()
def transform(net, src, w):
    if src.startswith("cp_"):
        name = src[3:]
        f = net(w, None)[name]
        y = interp(torch.from_numpy(f))
        return y, None
    if src.startswith("mn"):
        y = net.frames(w)
        ps = []
        for n in (1, 5):
            a = F.avg_pool1d(
                y.transpose(1, 2), n, 1, n // 2, count_include_pad=False
            ).transpose(1, 2)
            ps.append(
                interp(
                    net.classify(a).cpu()[:, :, MOB_IDS].clamp(0.0001, 0.9999).logit()
                )
            )
        return np.concatenate(ps, 2), align_mobile(y, net)
    y = net(w)
    return y, align_tag(y)


def network(src, v8, device):
    if src.startswith("cp_"):
        return Specialist(src[3:], device)
    if src.startswith("mn"):
        return MultiScale(v8 / "eff" / (src + ".pt"), device)
    if src == "yam":
        return Semantic(v8 / "yamnet.h5", device)
    return Encoder(src, device)


def yam(net, w):
    v = windowed(w)
    preds = [net.infer(v[i : i + 128]) for i in range(0, len(v), 128)]
    return [np.concatenate(y) for y in zip(*preds, strict=True)]


def compute(part, src, net, batch, blocks=None):
    t = time.time()
    base = CACHE / part
    out = base / (src + ".done")
    if out.exists():
        return
    m = index(part)
    if src == "yam":
        pp = []
        ee = []
        pending = []

        def flush():
            a, b = net.infer(np.concatenate(pending))
            pp.append(a)
            ee.append(b)
            pending.clear()

        for key, w in waves(part, blocks):
            pending.append(windowed(w))
            if sum(map(len, pending)) >= 128:
                flush()
        if pending:
            flush()
        np.save(base / "yam.npy", np.concatenate(pp))
        np.save(base / "yam_emb.npy", np.concatenate(ee).astype("f2"))
    else:
        x = (
            blocks
            if blocks is not None
            else np.memmap(base / "pcm.bin", mode="c", dtype="f").reshape(
                -1, BLOCK * HOP
            )
        )
        extra = src.startswith("cp_")
        with (base / (src + ".bin")).open("wb") as stream:
            aligned = []
            for i in range(0, len(x), batch):
                v, z = transform(net, src, x[i : i + batch])
                if not np.isfinite(v).all():
                    raise ValueError(src)
                if z is not None:
                    aligned.extend(z)
                if extra:
                    v = v[:, :, [4, 2, 8, 0, 1, 3, 5, 6, 7, 9]]
                for j, (a, b, l, r) in enumerate(m["chunks"][i : i + batch]):
                    assert b - a == r - l
                    v[j, l:r].astype("f2").tofile(stream)
        if extra and src != "cp_beats":
            f = base / (src + ".bin")
            d = np.fromfile(f, "f2").reshape(-1, 10)
            d[:, :3].tofile(f)
            d[:, 3:].tofile(base / (src + "_rest.bin"))
        if aligned:
            # V6 shifts the last chunk to fit the final one-second decision.
            # Recompute only for the small number of multi-block recordings.
            z = []
            k = 0
            for row in m["files"]:
                n = row[1]
                wcount = max(1, 1 + (n - SR) // 8000)
                if n <= 160000:
                    z.append(aligned[k][:wcount])
                else:
                    pcs = []
                    for q in m["chunks"][k:]:
                        if q[0] >= row[-1]:
                            break
                        pcs.append(x[k + len(pcs), q[2] * HOP : q[3] * HOP])
                    w = np.concatenate(pcs)[:n]
                    zz = []
                    for u, _, slot, _ in chunks(w):
                        zz.append(transform(net, src, u[None])[1][0, slot])
                    z.append(np.concatenate(zz))
                while k < len(m["chunks"]) and m["chunks"][k][0] < row[-1]:
                    k += 1
            np.save(base / (src + ".npy"), np.concatenate(z))
    out.write_text("feature pass done\n")
    print(part, src, len(m["files"]), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--v8", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sources", nargs="+", default=BB)
    opt = ap.parse_args()
    torch.set_num_threads(4)
    for part in opt.parts:
        if not (CACHE / part / "manifest.json").exists():
            make_pcm(part)
    for s in opt.sources:
        if all((CACHE / q / (s + ".done")).exists() for q in opt.parts):
            continue
        net = network(s, opt.v8, opt.device)
        for part in opt.parts:
            compute(part, s, net, 6 if s in ("mn40", "cp_beats") else 14)
        del net
        if opt.device == "mps":
            torch.mps.empty_cache()
