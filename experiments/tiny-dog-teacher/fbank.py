"""Exactly the 16 kHz Kaldi front end for the BEATs AudioSet checkpoint."""

import sys

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi
from data import load

torch.set_num_threads(3)
mel = kaldi.get_mel_banks(128, 512, 16000, 20.0, 0.0, 100.0, -500.0, 1.0)[0]
window = torch.hann_window(400, periodic=False) ** 0.85


def batch(a):
    s = torch.tensor(a) * 32768
    x = s.unfold(1, 400, 160)
    x = x - x.mean(-1, keepdim=True)
    x = x - 0.97 * torch.cat([x[:, :, :1], x[:, :, :-1]], dim=2)
    power = torch.fft.rfft(x * window, n=512).abs().square()[:, :, :256]
    f = (power @ mel.T).clamp_min(torch.finfo(torch.float32).eps).log()
    return (f - 15.41663) / (2 * 6.55582)


def split(name):
    wav = load(name, "pcm")
    x = kaldi.fbank(
        torch.tensor(wav[0:1]) * 32768,
        num_mel_bins=128,
        sample_frequency=16000,
        frame_length=25,
        frame_shift=10,
    )
    err = float((batch(wav[:1])[0] - (x - 15.41663) / (2 * 6.55582)).abs().max())
    print(name, "maximum check against kaldi", err, flush=True)
    assert err < 1e-4
    b = np.lib.format.open_memmap(
        name + "_fbank.npy", mode="w+", dtype=np.float32, shape=(len(wav), 96, 128)
    )
    for j in range(0, len(wav), 48):
        b[j : j + 48] = batch(wav[j : j + 48])[:, :96].numpy()
    b.flush()
    print(name, "ready", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        split(n)
