"""Frozen CLAP audio representations. No labels, names, or test transcripts.
No content is added to the 16 kHz recordings by the fixed rate conversion.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from canine import read_ckpt
from prompts12 import HASH, WORDS, M
from torch.nn import functional as F
from torchaudio.transforms import Resample
from transformers import (
    ClapAudioConfig,
    ClapAudioModelWithProjection,
    ClapFeatureExtractor,
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
MODELS = ROOT / "models"
SIZES = {
    "mid": (64, 384),
    "late": (32, 768),
    "semantic": (32, len(WORDS)),
    "global": (len(WORDS),),
}
SIZE = sum(int(np.prod(s)) for s in SIZES.values())


def unfurl(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, 4, h // 4, w).mean(3).reshape(n, c, -1).transpose(1, 2)


class Sound:
    def __init__(self, folder):
        d = ClapAudioConfig.from_pretrained(folder / "clap", local_files_only=True)
        if d.enable_fusion:
            raise ValueError("wrong checkpoint")
        net = ClapAudioModelWithProjection(d)
        raw = read_ckpt(folder / "clap.bin", HASH)
        ckpt = {
            k: v
            for k, v in raw.items()
            if k.startswith(("audio_model.", "audio_projection."))
        }
        net.load_state_dict(ckpt, strict=True, assign=True)
        self.net = net.eval()
        self.extractor = ClapFeatureExtractor(frequency_min=50, truncation="rand_trunc")
        self.fb = torch.from_numpy(self.extractor.mel_filters_slaney).float()
        self.resample = Resample(16000, 48000)
        self.window = torch.hann_window(1024)
        query = torch.load(M / "text12.pt", weights_only=True, map_location="cpu")
        if tuple(query["words"]) != WORDS or query["sha256"] != HASH:
            raise ValueError("prompt mismatch")
        self.types = F.normalize(query["projection"], dim=-1)

    def spectrum(self, u):
        base = torch.stft(u, 1024, 480, 1024, window=self.window, return_complex=True)
        power = base.abs().square().transpose(1, 2)
        q = 10 * (power @ self.fb).clamp_min(1e-10).log10()
        return q[:, None]

    def result(self, mel):
        out = self.net(mel, output_hidden_states=True)
        mid = unfurl(out.hidden_states[2])
        late = out.last_hidden_state.mean(2).transpose(1, 2)
        loc = F.normalize(self.net.audio_projection(late), dim=-1)
        direct = F.normalize(out.audio_embeds, dim=-1)
        return {
            "mid": mid,
            "late": late,
            "semantic": loc @ self.types.T,
            "global": direct @ self.types.T,
        }

    @torch.inference_mode()
    def check(self):
        torch.manual_seed(5401)
        x = torch.randn(2, 160000) * 0.042
        x[1, 40000:] = 0
        u = self.resample(x)
        test = self.spectrum(u)
        true = self.extractor(
            [v.numpy() for v in u], sampling_rate=48000, return_tensors="pt"
        )["input_features"].float()
        if true.shape != test.shape:
            raise ValueError("mel grid")
        a = self.result(test)
        b = self.result(true)
        projection = self.net.audio_projection(a["late"].mean(1))
        ref = F.normalize(projection, dim=-1) @ self.types.T
        torch.testing.assert_close(a["global"], ref, atol=2e-6, rtol=1e-4)
        err = {
            k: float(
                torch.linalg.vector_norm(a[k] - b[k]) / torch.linalg.vector_norm(b[k])
            )
            for k in SIZES
        }
        print("max mel", float((test - true).abs().max()), "relative", err, flush=True)
        if max(err.values()) > 0.002:
            raise ValueError("frontend consistency")
        for k, shape in SIZES.items():
            if a[k].shape != (2, *shape):
                raise ValueError(k)
        folded = (
            torch.arange(4 * 16)
            .reshape(4, 1, 16)
            .expand(4, 4, 16)
            .float()
            .reshape(1, 1, 16, 16)
        )
        torch.testing.assert_close(unfurl(folded).flatten(), torch.arange(64).float())

    @torch.inference_mode()
    def encode(self, wave):
        a = self.result(self.spectrum(self.resample(torch.from_numpy(wave))))
        z = torch.cat([a[k].reshape(len(wave), -1) for k in SIZES], 1).half().numpy()
        if z.shape != (len(wave), SIZE) or not np.isfinite(z).all():
            raise ValueError("nonfinite")
        return z


def read(p):
    n = len(index(p)["chunks"])
    path = CACHE / p / "clap54.bin"
    if path.stat().st_size != n * SIZE * 2:
        raise ValueError("incomplete")
    data = np.memmap(path, mode="r", dtype="f2", shape=(n, SIZE))
    out = {}
    s = 0
    for k, sh in SIZES.items():
        t = s + int(np.prod(sh))
        out[k] = data[:, s:t].reshape(n, *sh)
        s = t
    return out


def process(net, p, batch):
    n = len(index(p)["chunks"])
    path = CACHE / p / "clap54.bin"
    if path.is_file():
        read(p)
        return
    x = np.memmap(CACHE / p / "pcm.bin", mode="c", dtype="f").reshape(-1, 160000)
    if len(x) != n:
        raise ValueError("block count")
    tmp = path.with_suffix(".partial")
    start = time.time()
    with tmp.open("wb") as f:
        for i in range(0, n, batch):
            y = net.encode(x[i : i + batch])
            y.tofile(f)
            if i % (100 * batch) == 0 or i + batch >= n:
                print(
                    p,
                    min(n, i + batch),
                    n,
                    round(time.time() - start, 2),
                    time.strftime("%T"),
                    flush=True,
                )
    tmp.rename(path)
    read(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    net = Sound(args.assets)
    net.check()
    for p in args.parts:
        process(net, p, args.batch)
