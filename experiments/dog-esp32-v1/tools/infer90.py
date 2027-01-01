"""Sequential INT8 detector. Discard the first warm-up result in each recording."""

import hashlib
import json
import sys
import time

import numpy as np
import tensorflow as tf
from backbone import T
from contrast import normalize


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Network:
    def __init__(self, name, threads=1):
        self.name = name
        model = T / f"{name}.tflite"
        self.sha = sha(model)
        it = tf.lite.Interpreter(
            model_path=str(model),
            num_threads=threads,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        it.allocate_tensors()
        x, old = it.get_input_details()
        y, new = it.get_output_details()
        state_size = int(np.prod(old["shape"]))
        assert np.array_equal(old["shape"], new["shape"])
        self.channels = int(y["shape"][-1])
        self.planes = int(x["shape"][-1])
        assert tuple(x["shape"]) == (1, 48, 64, self.planes)
        assert tuple(y["shape"]) == (1, 6, 1, self.channels)
        if self.planes == 2:
            assert tuple(old["shape"]) == (1, 3, 1, self.channels)
        else:
            assert self.planes == 1 and self.channels == 64
            assert state_size in (192, 3072, 6144, 12288)
        assert old["quantization"] == new["quantization"]
        assert all(t["dtype"] == np.int8 for t in (x, old, y, new))
        self.it = it
        self.index = [int(t["index"]) for t in (x, old, y, new)]
        scale, zero = x["quantization"]
        codes = np.arange(-128, 128, dtype="f") / 16
        self.lookup = np.rint(codes / np.float32(scale)).astype("i") + zero
        self.lookup = self.lookup.clip(-128, 127).astype("i1")
        self.prev = np.full(old["shape"], old["quantization"][1], "i1")
        self.config = {
            "sha256": self.sha,
            "bytes": model.stat().st_size,
            "table": self.lookup.tolist(),
            "input": x["quantization"],
            "state": old["quantization"],
            "output": y["quantization"],
        }

    def run(self, p):
        dest = T / f"{self.name}_{p}_emb.npz"
        if dest.exists():
            assert np.load(dest)["sha"].item() == self.sha
            return
        layout = np.load(
            T / (p + ("_layout.npz" if p in ("test", "fresh") else "_labels.npz"))
        )
        x = np.load(T / (p + ".npy"), mmap_mode="r")
        ids = layout["ids"]
        assert len(x) == len(ids)
        newfile = np.r_[True, ids[:-1] != ids[1:]]
        assert not np.any(np.any(x[1:, :48] != x[:-1, 48:], axis=(1, 2)) & ~newfile[1:])
        out = np.empty((len(x), 6, self.channels), dtype="i1")
        xidx, prev, yidx, cache = self.index
        model = self.it
        start = time.time()
        for j in range(len(x)):
            if j % 512 == 0:
                chunk = x[j : j + 512].reshape(-1, 48, 64)
                if self.planes == 2:
                    chunk = normalize(chunk)
                block = self.lookup[chunk.astype("i2") + 128].reshape(
                    -1, 2, 1, 48, 64, self.planes
                )
            row = block[j % 512]
            if newfile[j]:
                self.prev.fill(self.config["state"][1])
                model.set_tensor(prev, self.prev)
                model.set_tensor(xidx, row[0])
                model.invoke()
                self.prev = model.get_tensor(cache)
            model.set_tensor(prev, self.prev)
            model.set_tensor(xidx, row[1])
            model.invoke()
            self.prev = model.get_tensor(cache)
            out[j] = model.get_tensor(yidx).reshape(6, self.channels)
            if j and j % 4000 == 0:
                print(self.name, p, j, round(time.time() - start, 2), flush=True)
        np.savez(dest, emb=out, sha=self.sha)
        print(self.name, p, len(ids), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        net = Network(n)
        (T / (n + "_io.json")).write_text(json.dumps(net.config, indent=2))
        for p in sys.argv[2:]:
            net.run(p)
