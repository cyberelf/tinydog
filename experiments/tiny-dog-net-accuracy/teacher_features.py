import numpy as np
from audio_data import read, sample
from scipy.fft import rfft


def patches(w):
    frames = np.lib.stride_tricks.sliding_window_view(w, 400, axis=-1)[:, ::160, :][
        :, :96
    ]
    X = np.abs(rfft(frames * np.hanning(401)[:-1].astype("f"), n=512, axis=-1))
    freq = np.log1p(np.arange(257)[:, None] * 16000.0 / 512 / 700)
    edges = np.linspace(np.log1p(125 / 700), np.log1p(7500 / 700), 66)
    W = np.maximum(0.0, 1.0 - np.abs(freq - edges[1:-1]) / (edges[1] - edges[0]))
    return np.log(0.001 + X @ W.astype("f"))


rows = [
    r for r in read("windows.csv") if int(r["breed"]) == -1 and int(r["split"]) >= 0
]
x = np.empty((len(rows), 96, 64), "f")
for j in range(0, len(rows), 80):
    x[j : j + 80] = patches(np.stack([sample(r) for r in rows[j : j + 80]]))
np.save("yam.npy", x)
print(x.shape)
