"""Export two V104 heads with exact cold-start masking. No audio or label access."""

from pathlib import Path
import argparse
import json
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from live109 import Live, front
from ort110 import DIM, N, MODELS, RES, Fast
from semantic import Semantic


class Features(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.net = enc.net
        self.register_buffer("w", enc.w)
        self.register_buffer("b", enc.b)
        self.register_buffer("selected", torch.tensor([0, 36, 38, 40, 41, 132]))

    def forward(self, m):
        emb = self.net(m).mean((2, 3))
        prob = torch.sigmoid(emb @ self.w + self.b)
        t = (0.00001 + prob).log() - (1.00001 - prob).log()
        return torch.cat(
            [t[:, 67:81], t.index_select(1, self.selected), emb.half().float(), t], 1
        )


class Heads(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x, valid):
        results = []
        for net in self.nets:
            z = ((x - net.mu) / net.scale).clamp(-7, 7)
            h = net.main(z) + net.skip(z[:, :, :20])
            for b in net.stack:
                # Cold-start left padding must be applied after normalization.
                q = F.pad((b.pre(h) * valid).transpose(1, 2), (b.width, 0))
                a, u = b.kernel(q).transpose(1, 2).chunk(2, dim=-1)
                h = h + b.project(a * torch.sigmoid(u))
            results.append(net.head(h[:, -1]))
        v = torch.stack(results).mean(0)
        return 0.6 * v[:, 4] + 0.4 * v[:, 5]


def export(m, inp, keys, stem):
    path = MODELS / (stem + ".onnx")
    torch.onnx.export(
        m.eval(),
        inp,
        str(path),
        input_names=keys,
        output_names=["value"],
        opset_version=17,
        dynamo=False,
    )


def run(a):
    MODELS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(11001)
    report = {}
    for mode in ["voice", "room"]:
        torch.manual_seed(11001)
        base = Live(a.yam, a.models, mode)
        if mode == "voice":
            export(
                Features(base.encoder), torch.zeros(1, 1, 96, 64), ["mel"], "features"
            )
            np.savez(
                MODELS / "bank.npz",
                hann=base.encoder.hann.numpy(),
                bank=base.encoder.bank.numpy(),
            )
        m = Heads(base.models)
        export(
            m, (torch.randn(1, N, DIM), torch.ones(1, N, 1)), ["frames", "mask"], mode
        )
        live = Fast(MODELS, mode)
        x = np.zeros((1, N, DIM), dtype="f")
        valid = np.zeros((1, N, 1), dtype="f")
        err = []
        feature = []
        for j in range(1, N + 1):
            a1 = (rng.normal(size=16000) * 0.012).astype("f")
            p, code = base.encoder.infer(a1[None])
            y = front(p[0], code[0])
            q = live.feature(a1[:15600])
            feature.append(float(np.max(abs(q - y))))
            x[:, :-1] = x[:, 1:].copy()
            x[:, -1] = y
            valid[0, -j:, 0] = 1
            with torch.no_grad():
                ref = torch.stack(
                    [net(torch.from_numpy(x[:, -j:]))[0, -1] for net in base.models]
                ).mean(0)
                old = float(0.6 * ref[4] + 0.4 * ref[5])
            z = float(live.head.predict(x, valid)[0])
            err.append(abs(old - z))
        result = dict(cold_lengths=N, head_max=max(err), feature_max=max(feature))
        print(mode, result, flush=True)
        if max(err) > 0.0002 or max(feature) > 0.04:
            raise ValueError("verification")
        report[mode] = result
    (RES / "proof110.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yam", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args())
