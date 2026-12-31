import hashlib
from pathlib import Path

import h5py
import mlx.core as mx
import numpy as np
from nets import binary
from sklearn.linear_model import LogisticRegression

p = Path("yam-full.h5")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"
)
h5 = h5py.File(p, "r")
layers = []
for j in range(1, 15):
    for t in ["conv"] if j == 1 else ["depthwise_conv", "pointwise_conv"]:
        key = f"layer{j}/{t}"
        bn = f"{key}/bn"
        depth = t == "depthwise_conv"
        w = h5[key + "/" + key + "/" + ("depthwise_" if depth else "") + "kernel:0"][:]

        def param(n):
            return h5[bn + "/" + bn + "/" + n + ":0"][:]

        norm = 1 / np.sqrt(param("moving_variance") + 1e-4)
        b = param("beta") - param("moving_mean") * norm
        wt = (
            w.transpose((2, 0, 1, 3) if depth else (3, 0, 1, 2))
            * norm[:, None, None, None]
        )
        stride = 2 if t != "pointwise_conv" and j in (1, 3, 5, 7, 13) else 1
        layers.append((mx.array(wt), mx.array(b), stride, depth))
coef = h5["logits/logits/kernel:0"][:]
bias = h5["logits/logits/bias:0"][:]


def enc(a):
    x = mx.array(a[..., None])
    for w, b, s, depth in layers:
        pad = 0
        if w.shape[1] > 1:
            if s == 1:
                pad = 1
            else:
                x = mx.pad(
                    x,
                    [
                        (0, 0),
                        (int(x.shape[1] % 2), 1),
                        (int(x.shape[2] % 2), 1),
                        (0, 0),
                    ],
                )
        x = mx.maximum(
            0,
            mx.conv2d(x, w, stride=s, padding=pad, groups=x.shape[3] if depth else 1)
            + b,
        )
    return np.array(x.mean((1, 2)))


X = np.load("yam.npy")
rows = []
for j in range(0, len(X), 80):
    rows.append(enc(X[j : j + 80]))
    if j % 2400 == 0:
        print(j, flush=True)
xx = np.concatenate(rows)
d = dict(np.load("detect.npz"))
sel = d["fold"] >= 0
tr = d["fold"][sel] == 5
y = d["y"][sel]
print("raw", binary((xx @ coef + bias)[~tr, 69], y[~tr]))
for c in [0.001, 0.01, 0.1, 1]:
    cls = LogisticRegression(C=c, max_iter=800).fit(xx[tr], y[tr])
    z = cls.decision_function(xx)
    print(c, binary(z[~tr], y[~tr]))
    if c == 0.1:
        np.save("teachd.npy", z[tr].astype("f"))
