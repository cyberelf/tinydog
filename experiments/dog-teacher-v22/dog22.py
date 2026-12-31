"""Load the public Dog2vec HuBERT checkpoint into torchaudio. Input is audio only."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.models import hubert_base
from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
from cache11 import BLOCK, HOP, CACHE, index
from speech14 import lengths
from assets22 import verify, ROOT

TAPS = ((2, 3, 4), (6, 7, 8), (10, 11, 12))
DIM = len(TAPS) * 768
RES = ROOT / "results"
MODELS = ROOT / "models"


class DictionaryRecord:
    """Only receives inactive metadata from a verified checkpoint."""


def state(path):
    verify(path)
    with torch.serialization.safe_globals(
        [(DictionaryRecord, "fairseq.data.dictionary.Dictionary")]
    ):
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    w = obj["model"]
    if any(not isinstance(x, torch.Tensor) for x in w.values()):
        raise ValueError("non-tensor parameter")
    q = _convert_state_dict(w)
    q.pop("label_embs_concat", None)
    net = hubert_base()
    net.load_state_dict(q, strict=True)
    return net.eval()


def run_encoder(net, x, ns):
    # This checkpoint uses GroupNorm across time at the first convolution.
    # Removing right padding for that operation prevents changing the short examples.
    layer, *rest = net.feature_extractor.conv_layers
    v = layer.conv(x[:, None, :])
    counts = (np.asarray(ns) - 10) // 5 + 1
    if np.all(counts == v.shape[2]):
        v = layer.layer_norm(v)
    else:
        width = v.shape[2]
        v = torch.cat(
            [
                F.pad(layer.layer_norm(row[None, :, :n]), (0, width - n))
                for row, n in zip(v, counts, strict=True)
            ]
        )
    v = F.gelu(v)
    n = torch.tensor(counts, device=x.device, dtype=torch.long)
    for layer in rest:
        v, n = layer(v, n)
    z = net.encoder.extract_features(v.transpose(1, 2), n)
    return z, n


class Dog:
    def __init__(self, path, device):
        self.net = state(path).to(device)
        self.device = device

    @torch.inference_mode()
    def eval(self, x, ns):
        wave = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        z, n = run_encoder(self.net, wave, ns)
        valid = np.maximum(1, (np.asarray(ns) - 400) // 320 + 1)
        if len(z) != 12 or not np.array_equal(n.cpu().numpy(), valid):
            raise ValueError("feature topology")
        take = np.minimum(np.arange(500)[None, :], valid[:, None] - 1)
        out = []
        for ids in TAPS:
            y = sum(F.layer_norm(z[i - 1], (768,)) for i in ids) / len(ids)
            y = y.cpu().numpy()[np.arange(len(wave))[:, None], take]
            out.append(y.reshape(len(wave), 250, 2, 768).mean(2))
        return np.concatenate(out, axis=2)


def tracks(p):
    path = CACHE / p / "d2v22.npy"
    a = np.load(path, mmap_mode="r")
    if a.shape != (index(p)["files"][-1][3], DIM):
        raise ValueError("missing tracks")
    return a


def batch(p):
    m = index(p)
    n = lengths(m)
    audio = np.memmap(CACHE / p / "pcm.bin", dtype="f", mode="c").reshape(
        -1, BLOCK * HOP
    )
    if len(audio) != len(n):
        raise ValueError("incomplete audio")
    return audio, n, m


def generate(p, model, size):
    out = CACHE / p / "d2v22.npy"
    if out.is_file():
        return tracks(p)
    tmp = out.with_suffix(".part.npy")
    x, n, m = batch(p)
    shape = (m["files"][-1][3], DIM)
    if not tmp.is_file():
        a = np.lib.format.open_memmap(tmp, dtype="f2", shape=shape, mode="w+")
        a[:] = np.nan
        a.flush()
        del a
    a = np.load(tmp, mmap_mode="r+")
    if a.shape != shape:
        raise ValueError("wrong feature cache shape")
    start = time.time()
    for i in range(0, len(n), size):
        group = m["chunks"][i : i + size]
        if np.isfinite(a[group[0][0] : group[-1][1]]).all():
            continue
        v = model.eval(x[i : i + size], n[i : i + size])
        if v.shape != (len(group), 250, DIM) or not np.isfinite(v).all():
            raise ValueError("bad features")
        for row, (l, r, u, b) in zip(v, group, strict=True):
            a[l:r] = row[u:b].astype("f2")
        if i % (size * 50) == 0 or i + size >= len(n):
            a.flush()
            print(
                p,
                min(i + size, len(n)),
                len(n),
                round(time.time() - start, 2),
                time.strftime("%T"),
                flush=True,
            )
    a.flush()
    if any(not np.isfinite(a[i : i + 5000]).all() for i in range(0, len(a), 5000)):
        raise ValueError("missing data")
    tmp.replace(out)
    return tracks(p)


@torch.inference_mode()
def test(model):
    x, n, _ = batch("strong")
    idx = [np.argmin(abs(n - 41000)), np.argmin(abs(n - 115000)), np.argmax(n)]
    wave = x[idx].copy()
    ns = n[idx].copy()
    wave[np.arange(wave.shape[1])[None, :] >= ns[:, None]] = 0
    q = torch.as_tensor(wave, device=model.device)
    z, _ = run_encoder(model.net, q, ns)
    errors = []
    for j, i in enumerate(ns):
        a, _ = model.net.extract_features(q[j : j + 1, :i])
        for f, h in zip(a, z, strict=True):
            diff = f[0] - h[j, : f.shape[1]]
            errors.append(
                float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(f[0]))
            )
    print("max relative discrepancy", model.device, max(errors), flush=True)
    if max(errors) > 0.008:
        raise ValueError("padded features changed")
    return model.eval(wave, ns)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--file", type=Path, default=Path("models/d2v22/dog2vec_130k_9.pt"))
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    net = Dog(a.file, a.device)
    if a.test:
        y = test(net)
        if a.device != "cpu":
            ref = test(Dog(a.file, "cpu"))
            error = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
            print("relative device difference", error, flush=True)
            if error > 0.01:
                raise ValueError("CPU/GPU mismatch")
    for p in a.parts:
        generate(p, net, a.size)
