"""Test the local PANNs implementation against an unfused, untiled CPU forward pass."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cache11 import waves
from scipy.signal import resample_poly
from torch.nn import functional as F

from gate114 import DOG, GATE, Gate, load_weights


@torch.inference_mode()
def reference(x, w):
    wave = F.pad(torch.from_numpy(x)[None, None], (512, 512), mode="reflect")

    def proj(name):
        return F.conv1d(
            wave, w["spectrogram_extractor.stft.conv_" + name + ".weight"], stride=320
        )[0]

    spectrum = proj("real").square() + proj("imag").square()
    mel = (spectrum.T @ w["logmel_extractor.melW"]).clamp_min(1e-10).log10() * 10

    def norm(x, name):
        return F.batch_norm(
            x,
            *(
                w[name + "." + k]
                for k in ("running_mean", "running_var", "weight", "bias")
            ),
        )

    z = norm(mel.T[None, :, :, None], "bn0").transpose(1, 3)
    for block in range(1, 7):
        for k in (1, 2):
            name = "conv_block" + str(block) + "."
            z = F.conv2d(z, w[name + f"conv{k}.weight"], padding=1)
            z = F.relu(norm(z, name + f"bn{k}"))
        if block != 6:
            z = F.avg_pool2d(z, 2)
    y = z.mean(dim=3)
    x = (F.max_pool1d(y, 3, 1, 1) + F.avg_pool1d(y, 3, 1, 1)).transpose(1, 2)
    h = F.relu(F.linear(x, w["fc1.weight"], w["fc1.bias"]))
    logits = F.linear(h, w["fc_audioset.weight"], w["fc_audioset.bias"])
    p = logits.sigmoid()[0, :, DOG].numpy().repeat(32)
    return np.pad(p, (0, len(mel) - len(p)), mode="edge")


def check(path, device):
    w = load_weights(path)
    model = Gate(path, device)
    result = []
    for part, n in (("valid", 10), ("event", 85), ("play", 16)):
        x = resample_poly(next(waves(part))[1][: n * 16000], 2, 1)
        r = reference(x, w)
        p = model(x)
        diff = float(np.max(abs(p - r)))
        disagreements = int(((r >= GATE) != (p >= GATE)).sum())
        if diff >= 0.0005 or disagreements:
            raise ValueError((part, diff, disagreements))
        result.append(
            {"part": part, "frames": len(p), "max_error": diff, "differ": disagreements}
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weight", type=Path, default=Path("panns.pth"))
    cli.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = cli.parse_args()
    torch.set_num_threads(3)
    result = check(args.weight, args.device)
    print(result, flush=True)
    dest = Path("out114/parity.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
