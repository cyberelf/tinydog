"""Reconstruct the teacher path for the ten DESED events from the stage-2 weights."""

from pathlib import Path

import torch
from assets70 import FILE, verify
from backbone import spectrum, tokens, transformer
from specialist import Specialist, dense, mel, subset
from torch import nn
from torch.nn import functional as F

DOG = 4
CLASSES = (
    "alarm",
    "blender",
    "cat",
    "dishes",
    "dog",
    "shaver",
    "frying",
    "water",
    "speech",
    "vacuum",
)


def read(folder):
    f = Path(folder) / "atst70" / FILE
    verify(f)
    state = torch.load(f, weights_only=True, map_location="cpu", mmap=True)[
        "state_dict"
    ]
    return subset(state, "sed_teacher.")


def features(x):
    a = mel()(torch.as_tensor(x, dtype=torch.float32)).clamp_min(1.0e-5)
    db = (20.0 * a.log10()).clamp(-50.0, 80.0)
    lo = db.amin((1, 2), keepdim=True)
    db = (db - lo) / (db.amax((1, 2), keepdim=True) - lo + 1.0e-8)
    return db.transpose(1, 2).unsqueeze(1).contiguous(), spectrum(x, "atst")


class Net:
    def __init__(self, state, device):
        self.device = device
        self.w = {
            k: v.to(device)
            for k, v in state.items()
            if k.startswith(("cnn.", "cat_tf."))
        }
        self.a = {k: v.to(device) for k, v in subset(state, "atst_frame.atst.").items()}
        # V6 returns embeddings plus an optional output. Keep only embeddings.
        self.a["strong_head.weight"] = torch.zeros((1, 768), device=device)
        self.gru = nn.GRU(128, 128, 2, batch_first=True, bidirectional=True).eval()
        self.gru.load_state_dict(subset(state, "rnn.rnn."), strict=True)
        self.final = {
            k: v for k, v in state.items() if k.startswith(("dense.", "dense_softmax."))
        }

    @torch.inference_mode()
    def forward(self, x):
        db, a = features(x)
        conv = Specialist.conv(self, db.to(self.device))
        ix = tokens(a.to(self.device), "atst", self.a)
        h = transformer(ix, self.a, "atst")[:, :, :768].cpu()
        t = F.adaptive_avg_pool1d(h.transpose(1, 2), conv.shape[1]).transpose(1, 2)
        q = dense(torch.cat([conv, t.to(self.device)], dim=-1), self.w, "cat_tf")
        r = self.gru(q.cpu())[0]
        z = dense(r, self.final, "dense")
        w = dense(r, self.final, "dense_softmax").softmax(-1).clamp(1.0e-7, 1.0)
        scene = (z.sigmoid() * w).sum(1) / w.sum(1)
        if z.shape != (len(x), 156, 10) or not torch.isfinite(z).all():
            raise ValueError("frames")
        return z, scene, conv.cpu(), h, r
