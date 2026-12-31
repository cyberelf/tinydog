"""Human-speech SSL as a complementary view, with no text or speaker lookup.
Only the pinned tensors are read. Mask the padded tail in every audio block.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import BLOCK, CACHE, HOP, index
from torch.nn import functional as F

from domain14 import sha

REPO = "microsoft/wavlm-base-plus"
REV = "4c66d4806a428f2e922ccfa1a962776e232d487b"
CHECK = {
    "pytorch_model.bin": "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
    "config.json": "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4",
    "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
}
TAPS = ((3, 4, 5), (8, 9, 10))
DIM = 768 * len(TAPS)


def lengths(m):
    out = []
    pos = 0
    for a, b, l, r in m["chunks"]:
        while m["files"][pos][3] <= a:
            pos += 1
        _, size, start, end = m["files"][pos]
        assert start <= a < b <= end and r - l == b - a
        chunk_start = (a - l - start) * HOP
        assert chunk_start >= 0
        n = min(BLOCK * HOP, size - chunk_start)
        if n < 1 or (n + HOP - 1) // HOP < r:
            raise ValueError("misaligned terminal frame")
        out.append(max(n, 400))
    return np.array(out)


class Frozen:
    def __init__(self, root, device):
        from transformers import WavLMConfig, WavLMModel

        base = Path(root) / "wavlm14"
        for f, h in CHECK.items():
            if sha(base / f) != h:
                raise ValueError(f)
        config = WavLMConfig.from_json_file(str(base / "config.json"))
        state = torch.load(
            base / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
        model = WavLMModel(config)
        model.load_state_dict(state, strict=True)
        model.encoder.layers = model.encoder.layers[: max(map(max, TAPS))]
        self.model = model.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, x, ns):
        # Official feature extractor uses 16 kHz and do_normalize=False.
        wave = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        mask = torch.arange(BLOCK * HOP)[None, :] < torch.tensor(ns)[:, None]
        outputs = self.model(
            wave, attention_mask=mask.long().to(self.device), output_hidden_states=True
        )
        result = []
        valid = np.maximum(1, (np.asarray(ns) - 400) // 320 + 1)
        take = np.minimum(np.arange(500)[None, :], valid[:, None] - 1)
        for taps in TAPS:
            y = sum(F.layer_norm(outputs.hidden_states[i], (768,)) for i in taps) / len(
                taps
            )
            assert y.shape[1:] == (499, 768)
            y = y.cpu().numpy()[np.arange(len(wave))[:, None], take, :]
            result.append(y.reshape(len(wave), 250, 2, 768).mean(2))
        return np.concatenate(result, axis=2)


def tracks(p):
    m = index(p)
    n = m["files"][-1][3]
    f = CACHE / p / "wavlm14.bin"
    if f.stat().st_size != n * DIM * 2:
        raise ValueError("feature length")
    return np.memmap(f, dtype="f2", mode="r", shape=(n, DIM))


def generate(p, model, batch):
    folder = CACHE / p
    m = index(p)
    n = lengths(m)
    pcm = np.memmap(
        folder / "pcm.bin", mode="c", dtype="f", shape=(len(n), BLOCK * HOP)
    )
    out = folder / "wavlm14.bin"
    if out.exists():
        tracks(p)
        return
    start = time.time()
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as dest:
        for i in range(0, len(n), batch):
            v = model(pcm[i : i + batch], n[i : i + batch])
            if v.shape[1:] != (BLOCK, DIM) or not np.isfinite(v).all():
                raise ValueError("invalid speech features")
            for j, (a, b, l, r) in enumerate(m["chunks"][i : i + batch]):
                assert a * 2 * DIM == dest.tell()
                v[j, l:r].astype("f2").tofile(dest)
            if i % (batch * 50) == 0 or i + batch >= len(n):
                print(
                    "wavlm14",
                    p,
                    min(i + batch, len(n)),
                    len(n),
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    tmp.replace(out)
    tracks(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--assets", type=Path, default=Path("models"))
    a = ap.parse_args()
    torch.set_num_threads(3)
    net = Frozen(a.assets, a.device)
    for p in a.parts:
        generate(p, net, a.batch)
