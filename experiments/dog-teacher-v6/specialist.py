"""Inference for EMA weights from CPJKU/cpjku_dcase24 stage 2. No data source inputs."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from audio4 import ROOT
from backbone import spectrum, tokens, transformer
from safetensors.torch import load_file
from torch import nn
from torchaudio.compliance.kaldi import fbank
from torchaudio.transforms import MelSpectrogram


@lru_cache
def mel():
    return MelSpectrogram(
        16000,
        n_fft=2048,
        win_length=2048,
        hop_length=256,
        n_mels=128,
        window_fn=torch.hamming_window,
        wkwargs={"periodic": False},
        power=1.0,
    )


def cnn_input(wave):
    m = mel()(torch.as_tensor(wave))
    db = (20 * m.clamp_min(1.0e-5).log10()).clamp(-50, 80)
    lo = db.amin((-1, -2), keepdim=True)
    x = (db - lo) / (db.amax((-1, -2), keepdim=True) - lo + 1.0e-8)
    return (x * 2 - 1).transpose(1, 2).unsqueeze(1).contiguous()


def subset(d, prefix):
    return {k[len(prefix) :]: v for k, v in d.items() if k.startswith(prefix)}


def dense(a, w, p):
    return F.linear(a, w[p + ".weight"], w.get(p + ".bias"))


def beats_mel(wave):
    return (
        torch.stack(
            [
                fbank(
                    y[None] * 32768,
                    num_mel_bins=128,
                    sample_frequency=16000,
                    frame_length=25,
                    frame_shift=10,
                )
                for y in torch.as_tensor(wave)
            ]
        )[:, None]
        - 15.41663
    ) / (2 * 6.55582)


def relative_bias(w):
    ix = torch.arange(496)
    steps = ix[None] - ix[:, None]
    mag = steps.abs()
    bins = torch.where(
        mag < 80, mag, 80 + (torch.log10(mag.clamp_min(80) / 80) * 80).long()
    ).clamp_max(159)
    table = w["encoder.layers.0.self_attn.relative_attention_bias.weight"].cpu()
    bias = table[bins + 160 * (steps > 0)].permute(2, 0, 1).contiguous()
    return bias


def beats(x, w, bias):
    def ln(a, p):
        return F.layer_norm(a, (a.size(-1),), w[p + ".weight"], w[p + ".bias"])

    x = F.conv2d(x, w["patch_embedding.weight"], stride=16).flatten(2).transpose(1, 2)
    x = dense(ln(x, "layer_norm"), w, "post_extract_proj")
    pos = F.conv1d(
        x.transpose(1, 2), w["pos"], w["encoder.pos_conv.0.bias"], padding=64, groups=16
    )
    x = ln(x + F.gelu(pos[:, :, :-1].transpose(1, 2)), "encoder.layer_norm")
    b, t, c = x.shape
    alpha = 24**0.25
    for i in range(12):
        p = f"encoder.layers.{i}."
        att = p + "self_attn."
        q, k, v = [
            dense(x, w, att + key + "_proj").view(b, t, 12, 64).transpose(1, 2)
            for key in "qkv"
        ]
        g = dense(q, w, att + "grep_linear").reshape(b, 12, t, 2, 4).sum(-1).sigmoid()
        a, d = g.chunk(2, -1)
        mask = (a * (d * w[att + "grep_a"] - 1) + 2) * bias
        z = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            .transpose(1, 2)
            .reshape(b, t, c)
        )
        x = ln(alpha * x + dense(z, w, att + "out_proj"), p + "self_attn_layer_norm")
        y = dense(F.gelu(dense(x, w, p + "fc1")), w, p + "fc2")
        x = ln(alpha * x + y, p + "final_layer_norm")
    return x


class Specialist:
    def __init__(self, name, device="cpu"):
        self.name = name
        self.device = device
        self.dt = torch.float32 if device == "cpu" else torch.float16
        d = load_file(str(ROOT / "weights" / (name + ".safetensors")))
        self.rnn = nn.GRU(256, 256, 2, batch_first=True, bidirectional=True)
        self.rnn.load_state_dict(subset(d, "rnn.rnn."))
        self.rnn.eval()
        self.output = {k: v.float() for k, v in d.items() if k.startswith("dense.")}
        self.w = {
            k: v.to(device, self.dt)
            for k, v in d.items()
            if not k.startswith(("rnn.", "dense"))
        }
        self.enc = subset(
            self.w, "as_model.model." + ("atst." if name == "atst" else "")
        )
        if name != "beats":
            self.enc.update(subset(self.w, "as_model.head_linear_layer."))
            for k in ("weight", "bias"):
                self.enc["strong_head." + k] = self.enc.pop(k)
        else:
            p = "encoder.pos_conv.0.parametrizations.weight.original"
            a, b = [self.enc[p + str(i)].float().cpu() for i in range(2)]
            self.enc["pos"] = (a * b / b.norm(dim=(0, 1), keepdim=True)).to(
                device, self.dt
            )
            self.bias = relative_bias(self.enc).to(device, self.dt)

    def conv(self, x):
        for i in range(7):
            p = "cnn.cnn."
            k = p + "conv" + str(i)
            x = F.conv2d(x, self.w[k + ".weight"], self.w[k + ".bias"], padding=1)
            k = p + "batchnorm" + str(i) + "."
            stats = [
                self.w[k + a] for a in ("running_mean", "running_var", "weight", "bias")
            ]
            x = F.batch_norm(x, *stats, training=False, eps=0.001)
            gate = dense(x.permute(0, 2, 3, 1), self.w, p + "cg" + str(i) + ".linear")
            x = x * torch.sigmoid(gate.permute(0, 3, 1, 2))
            x = F.avg_pool2d(x, (2 if i < 2 else 1, 2))
        return x.squeeze(-1).transpose(1, 2)

    @torch.inference_mode()
    def __call__(self, wave, lengths):
        z = self.conv(cnn_input(wave).to(self.device, self.dt))
        if self.name == "beats":
            y = beats(beats_mel(wave).to(self.device, self.dt), self.enc, self.bias)
        else:
            x = spectrum(wave, self.name).to(self.device, self.dt)
            x = tokens(x, self.name, self.enc)
            y = transformer(x, self.enc, self.name)[:, :, 768:]
        if self.name == "atst":
            y = (
                F.adaptive_avg_pool1d(y.cpu().float().transpose(1, 2), 156)
                .transpose(1, 2)
                .to(self.device, self.dt)
            )
        else:
            index = torch.floor((torch.arange(156) + 0.5) * y.shape[1] / 156).long()
            y = y.index_select(1, index.to(self.device))
        u = dense(torch.cat([z, y], -1), self.w, "cat_tf")
        h, _ = self.rnn(u.cpu().float())
        return {self.name: dense(h, self.output, "dense")[:, :, :10].numpy().copy()}
