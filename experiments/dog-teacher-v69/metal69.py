"""AudioSep inference with native FFTs, prompt-conditioned affine layers and NHWC convolutions."""

import mlx.core as mx
import numpy as np
import torch
from assets69 import MODELS, NET, load


def parameters(root):
    w = load(root / "sep69", NET)["state_dict"]
    with np.load(MODELS / "text69.npz", allow_pickle=False) as q:
        vectors = q["queries"]
    return {
        k[len("ss_model.") :]: v for k, v in w.items() if k.startswith("ss_model.")
    }, vectors


def fourier(waves):
    x = torch.from_numpy(np.ascontiguousarray(waves, dtype="f"))
    return (
        torch.stft(
            x,
            n_fft=2048,
            hop_length=320,
            window=torch.hann_window(2048),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        .transpose(1, 2)
        .contiguous()
    )


def rebuild(original, output, n):
    a = torch.from_numpy(np.array(output, dtype="f", copy=True))
    gain = torch.sigmoid(a[..., 0])
    angle = torch.view_as_complex(a[..., 1:].tanh().contiguous())
    phase = angle / angle.abs().clamp_min(1.0e-10)
    z = original * gain * phase
    return torch.istft(
        z.transpose(1, 2),
        n_fft=2048,
        hop_length=320,
        window=torch.hann_window(2048),
        center=True,
        length=n,
    ).numpy()


class Separator:
    def __init__(self, params, questions, half):
        self.dtype = mx.float16 if half else mx.float32
        self.conv = {}
        self.bn = {}
        self.up = {}
        base = {k[5:]: v.numpy() for k, v in params.items() if k.startswith("base.")}
        for key, v in base.items():
            if not key.endswith(".weight") or key.startswith(("istft.", "stft.")):
                continue
            name = key[:-7]
            if v.ndim == 1:
                scale = v / np.sqrt(base[name + ".running_var"] + 1.0e-5)
                shift = base[name + ".bias"] - scale * base[name + ".running_mean"]
                if name == "bn0":
                    self.initial = (mx.array(scale), mx.array(shift))
                    continue
                parent, kind = name.rsplit(".", 1)
                prefix = "film." + parent.replace(".", "->") + "->beta" + kind[-1]
                if prefix + ".weight" not in params:
                    continue
                beta = (
                    questions @ params[prefix + ".weight"].numpy().T
                    + params[prefix + ".bias"].numpy()
                )
                self.bn[name] = (
                    mx.array(scale).astype(self.dtype),
                    mx.array(beta + shift).astype(self.dtype),
                )
            else:
                if name.startswith("decoder_block") and name.count(".") == 1:
                    # Kernel size equals stride. A linear layer and pixel shuffle
                    # have no overlap and are equivalent to the transpose conv.
                    a, b, h, w = v.shape
                    self.up[name] = (
                        mx.array(v.transpose(0, 2, 3, 1).reshape(a, -1)).astype(
                            self.dtype
                        ),
                        h,
                        w,
                        b,
                    )
                else:
                    self.conv[name] = mx.array(v.transpose(0, 2, 3, 1)).astype(
                        self.dtype
                    )
                if name + ".bias" in base:
                    self.conv[name + ".bias"] = mx.array(base[name + ".bias"]).astype(
                        self.dtype
                    )
        mx.eval(self.bn, self.conv, self.initial, *[k[0] for k in self.up.values()])
        if len(self.up) != 6:
            raise ValueError("decoder")

    def convolve(self, x, name):
        k = self.conv[name]
        return mx.conv2d(x, k, padding=k.shape[1] // 2) + self.conv.get(
            name + ".bias", 0.0
        )

    def activate(self, x, name, i):
        scale, shift = self.bn[name]
        val = x * scale + shift[i]
        return mx.maximum(val, val * 0.01)

    def residual(self, x, name, i):
        h = self.activate(x, name + ".bn1", i)
        h = self.convolve(h, name + ".conv1")
        h = self.activate(h, name + ".bn2", i)
        h = self.convolve(h, name + ".conv2")
        if name + ".shortcut" in self.conv:
            x = self.convolve(x, name + ".shortcut")
        return x + h

    def decode(self, x, name, i):
        y = self.activate(x, name + ".bn1", i)
        k, h, w, c = self.up[name + ".conv1"]
        b, t, f, _ = x.shape
        a = (y @ k).reshape(b, t, f, h, w, c).transpose(0, 1, 3, 2, 4, 5)
        return a.reshape(b, t * h, f * w, c) + self.conv.get(name + ".conv1.bias", 0.0)

    def mask(self, mag, query):
        b, l, f = mag.shape
        assert f == 1025
        scale, offset = self.initial
        h = mx.array(mag) * scale + offset
        h = mx.pad(h[:, :, :1024], [(0, 0), (0, (-l) % 32), (0, 0)])
        h = self.convolve(h[..., None].astype(self.dtype), "pre_conv")
        skip = []
        for j in range(1, 7):
            row = self.residual(h, f"encoder_block{j}.conv_block1", query)
            skip.append(row)
            _, t, f, c = row.shape
            k = 1 if j == 6 else 2
            h = row.reshape(b, t // k, k, f // 2, 2, c).mean(axis=(2, 4))
        h = self.residual(h, "conv_block7a.conv_block1", query)
        for j in range(1, 7):
            name = f"decoder_block{j}"
            h = self.decode(h, name, query)
            h = self.residual(
                mx.concatenate([h, skip.pop()], axis=-1), name + ".conv_block2", query
            )
        h = self.convolve(h, "after_conv")
        y = mx.pad(h[:, :l], [(0, 0), (0, 0), (0, 1), (0, 0)]).astype(mx.float32)
        return y

    def infer(self, waves, query=0):
        ft = fourier(waves)
        mask = self.mask(ft.abs().clamp_min(1.0e-5).numpy(), query)
        return rebuild(ft, mask, waves.shape[1])
