import time

import mlx.core as mx
from backbone import T, layers, np


def encode(p, depth=10):
    start = time.time()
    x = np.load(T / f"{p}.npy", mmap_mode="r")
    labels = np.load(T / f"{p}_labels.npz")
    match = labels["ids"][1:] == labels["ids"][:-1]
    assert not np.any((x[1:, :48] != x[:-1, 48:]).any((1, 2)) & match)
    layers0 = []
    for i, s, d, w, b in layers(depth):
        weight = mx.array(w.transpose((2, 0, 1, 3) if d else (3, 0, 1, 2)).copy())
        layers0.append((i, s, d, weight, mx.array(b)))

    @mx.compile
    def fn(u):
        a = u.reshape(-1, 48, 64, 1)
        o = []
        for i, s, d, w, b in layers0:
            if s == 2:
                a = mx.pad(a, [(0, 0), (0, 1), (0, 1), (0, 0)])
            a = mx.conv2d(
                a,
                w,
                stride=s,
                padding=int(s == 1 and w.shape[1] > 1),
                groups=b.shape[0] if d else 1,
            )
            a = mx.maximum(a + b, 0)
            if i == 5 and not d:
                a = a.reshape(-1, 12, 8, 256)
            if not d and i in (7, 10):
                o.append(a.mean(2))
        return o

    results = {}
    for j in range(0, len(x), 128):
        feats = fn(mx.array(x[j : j + 128].astype("f")[..., None] / 16))
        mx.eval(feats)
        for k, a in zip((7, 10), feats, strict=True):
            results.setdefault(k, []).append(np.asarray(a).astype("f2"))
    for k, z in results.items():
        np.save(T / f"{p}_mean{k}.npy", np.vstack(z))
    print("features", p, len(x), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    for p in ["valid", "cal", "room", "strong", "weak"]:
        encode(p)
