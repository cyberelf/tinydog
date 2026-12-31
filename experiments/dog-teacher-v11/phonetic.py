"""Dog HuBERT embeddings as a separate, household-only research branch."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import BLOCK, CACHE, HOP, index
from canine import HUBERT_HASH, read_ckpt
from halfgrid import counts
from torchaudio.models import hubert_base
from torchaudio.models.wav2vec2.utils.import_fairseq import _map_key


class Placeholder:
    """Only consumes the unused training dictionary metadata."""


class Encoder:
    def __init__(self, folder, device, dtype=None):
        with torch.serialization.safe_globals(
            [(Placeholder, "fairseq.data.dictionary.Dictionary")]
        ):
            d = read_ckpt(Path(folder) / "dog_hubert_stage2_130k.pt", HUBERT_HASH)
        enc = hubert_base()
        omit = ("mask_emb", "label_embs_concat", "final_proj.weight", "final_proj.bias")
        w = {_map_key(k): t for k, t in d["model"].items() if k not in omit}
        enc.load_state_dict(w, strict=True)
        self.dt = dtype or torch.float32
        self.net = enc.to(device, self.dt).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, wave, layers=(6, 11)):
        x = torch.as_tensor(wave).to(self.device, self.dt)
        hidden, _ = self.net.extract_features(x, num_layers=max(layers))
        out = []
        for l in layers:
            v = hidden[l - 1].float()
            assert v.shape[1:] == (499, 768)
            # Consecutive 20 ms steps, extend final cell with last valid representation.
            v = torch.cat([v, v[:, -1:]], dim=1).reshape(len(x), 20, 25, 768)
            out.append(v.mean(2))
        return torch.cat(out, dim=-1).cpu().numpy()


def extract(net, part, batch):
    if part in ("strong", "valid", "test"):
        raise ValueError("shared provenance")
    base = CACHE / part
    path = base / "half_phone.npy"
    if path.exists():
        return
    m = index(part)
    t = time.time()
    x = np.fromfile(base / "pcm.bin", dtype="f").reshape(-1, BLOCK * HOP)
    z = []
    for i in range(0, len(x), batch):
        y = net(x[i : i + batch])
        if not np.isfinite(y).all():
            raise ValueError("nonfinite")
        z.append(y.astype("f2"))
    z = np.concatenate(z)
    out = []
    p = 0
    for row, n in zip(m["files"], counts(m["files"]), strict=True):
        loc = (np.arange(n) * 2 + 1) * 25 // 4 + row[2]
        which = np.minimum(loc, row[3] - 1)
        k = p
        while p < len(z) and m["chunks"][p][0] < row[3]:
            p += 1
        blocks = m["chunks"][k:p]
        who = np.searchsorted([r for _, r, _, _ in blocks], which, side="right")
        slot = (
            loc - row[2]
        ) // 12  # overwritten below for nonuniform alternating cells
        slot = (
            np.arange(n)
            - np.array([((a - l - row[2]) * 2) // 25 for a, b, l, r in blocks])[who]
        )
        assert (slot >= 0).all() and (slot < 20).all()
        out.append(z[k + who, slot])
    np.save(path, np.vstack(out))
    print("phone", part, len(x), round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--assets", type=Path, default=Path("models"))
    a = p.parse_args()
    torch.set_num_threads(2)
    net = Encoder(a.assets, a.device)
    for part in a.parts:
        extract(net, part, a.batch)
