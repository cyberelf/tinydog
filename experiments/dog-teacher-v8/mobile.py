"""Independent inference adapter for EfficientAT MN AudioSet weights.

https://github.com/fschmid56/EfficientAT (model release v0.0.1).
The linear classification head is evaluated after pooling different time spans.
"""

import torch
import torchaudio
from torch import nn
import torch.nn.functional as F
from scipy.signal import resample_poly


class Gate(nn.Module):
    def __init__(self, w, k):
        super().__init__()
        self.p = w[k + ".fc1.weight"]
        self.a = w[k + ".fc1.bias"]
        self.q = w[k + ".fc2.weight"]
        self.b = w[k + ".fc2.bias"]

    def forward(self, x):
        v = F.relu(F.linear(x.mean((2, 3)), self.p, self.a))
        return x * F.linear(v, self.q, self.b).sigmoid()[:, :, None, None]


class Stage(nn.Module):
    def __init__(self, modules, skip):
        super().__init__()
        self.seq = nn.Sequential(*modules)
        self.skip = skip

    def forward(self, x):
        y = self.seq(x)
        return x + y if self.skip else y


class MultiScale:
    def __init__(self, file, device="cpu"):
        self.device = device
        w = torch.load(file, map_location="cpu", weights_only=True)
        self.weights = {
            k: v.to(device) for k, v in w.items() if k.startswith("classifier")
        }

        def conv(k, s):
            weight = w[k + ".0.weight"]
            cout, cin, width, _ = weight.shape
            scale = w[k + ".1.weight"] * torch.rsqrt(w[k + ".1.running_var"] + 0.001)
            bias = w[k + ".1.bias"] - w[k + ".1.running_mean"] * scale
            groups = cout if cin == 1 and k != "features.0" else 1
            op = nn.Conv2d(cin * groups, cout, width, s, width // 2, groups=groups)
            op.weight = nn.Parameter(weight * scale[:, None, None, None], False)
            op.bias = nn.Parameter(bias, False)
            return op

        seq = [conv("features.0", 2), nn.Hardswish()]
        for i in range(1, 16):
            base = "features.%d.block." % i
            keys = sorted(
                {k[len(base) :].split(".")[0] for k in w if k.startswith(base)}
            )
            ops = []
            stride = 2 if i in (2, 4, 7, 13) else 1
            for key in keys:
                k = base + key
                if k + ".0.weight" not in w:
                    prefix = k + ".conc_se_layers.0"
                    ops.append(
                        Gate(
                            {
                                n: t.to(device)
                                for n, t in w.items()
                                if n.startswith(prefix)
                            },
                            prefix,
                        )
                    )
                    continue
                op = conv(k, stride if w[k + ".0.weight"].shape[-1] > 1 else 1)
                ops.append(op)
                if key != keys[-1]:
                    ops.append(nn.ReLU() if i <= 6 else nn.Hardswish())
            seq.append(
                Stage(ops, stride == 1 and ops[0].in_channels == ops[-1].out_channels)
            )
        seq.extend([conv("features.16", 1), nn.Hardswish()])
        self.net = (
            nn.Sequential(*seq)
            .eval()
            .to(device=device, memory_format=torch.channels_last)
        )
        self.bank = F.pad(
            torchaudio.compliance.kaldi.get_mel_banks(
                128, 1024, 32000, 0.0, 15000.0, 100.0, -500.0, 1.0
            )[0],
            (0, 1),
        )
        self.win = torch.hann_window(800, periodic=False)

    @torch.inference_mode()
    def frames(self, pcm):
        x = torch.as_tensor(resample_poly(pcm, 2, 1, axis=1), dtype=torch.float32)
        x = x[:, 1:] - 0.97 * x[:, :-1]
        energy = (
            torch.stft(x, 1024, 320, 800, window=self.win, return_complex=True)
            .abs()
            .square()
        )
        mel = ((self.bank @ energy + 1.0e-5).log() + 4.5) * 0.2
        return self.net(mel[:, None].to(self.device)).mean(2).transpose(1, 2)

    @torch.inference_mode()
    def classify(self, x):
        def fc(k, inp):
            return F.linear(
                inp,
                self.weights["classifier." + k + ".weight"],
                self.weights["classifier." + k + ".bias"],
            )

        return fc("5", F.hardswish(fc("2", x))).sigmoid()

    @torch.inference_mode()
    def aligned(self, pcm):
        f = self.frames(pcm)
        centers = (torch.arange(19) * 0.5 + 0.5)[:, None]
        times = torch.arange(f.size(1))[None, :] * 0.32
        kernels = []
        for width in (0.45, 0.95):
            a = torch.exp(-0.5 * ((centers - times) / width).square())
            kernels.append(a / a.sum(1, keepdims=True))
        kernels.append(torch.full_like(a, 1 / f.size(1)))
        feat = torch.cat(kernels).to(self.device) @ f
        # Animal, pet, dog, bark, yip, howl, bow-wow, growl, whimper, cat,
        # purr, meow, hiss, caterwaul, breathing, snore, pant, snort, speech.
        probs = self.classify(feat)[:, :, [*range(72, 86), 41, 43, 45, 46, 0]]
        return probs.reshape(len(pcm), 3, 19, -1).transpose(1, 2).cpu().numpy()
