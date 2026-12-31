"""Whitened autocorrelation of short frames. Training ablation only. No second FFT is deployed."""

import sys

import numpy as np
from audio_data import powers, sample
from scipy.fft import irfft


def acf(w):
    p = powers(w)
    z = irfft(np.sqrt(np.maximum(0.0, p)), n=512)
    denom = np.maximum(z[:, :, :1], 1.0e-7)
    return np.clip(z[:, :, 8:136:2] * 3.0 / denom, -1.0, 1.0).astype("f")


def gen(name):
    data = np.load(name + ".npz")
    paths = data["paths"]
    starts = data["start"]
    out = []
    for k in range(0, len(paths), 80):
        out.append(
            acf(
                np.stack(
                    [
                        sample(dict(path=p, offset=t))
                        for p, t in zip(
                            paths[k : k + 80], starts[k : k + 80], strict=True
                        )
                    ]
                )
            )
        )
    x = np.concatenate(out)
    print(name, x.shape, flush=True)
    np.save(name + "_pitch.npy", x)


if __name__ == "__main__":
    gen(sys.argv[1])
