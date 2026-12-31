"""Mid-level audio features for an independent time detector. No dog-specific pretraining."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from canine import save_tracks
from soundtags import Tagger
from specialist import Specialist, beats, beats_mel, cnn_input, dense
from torch.nn import functional as F


def aligned(x, width):
    return F.interpolate(
        x.float().cpu().transpose(1, 2), size=width, mode="linear", align_corners=False
    ).transpose(1, 2)


class Hidden:
    def __init__(self, key, folder, device):
        self.key = key
        self.device = device
        if key == "cp12":
            self.net = Specialist("beats", device)
        elif key == "as12":
            self.net = Tagger("asbeats", folder, device)
        elif key != "mel12":
            raise ValueError(key)

    @torch.inference_mode()
    def __call__(self, w):
        if self.key == "as12":
            y = self.net.encode(w).float().cpu().transpose(1, 2)
            # The eight frequency tokens for each 160 ms patch are originally contiguous.
            # Keep local subband contrast with the same projection as the generic head.
            z = F.adaptive_avg_pool1d(y, 250).transpose(1, 2)
        elif self.key == "mel12":
            m = beats_mel(w)[:, 0]
            z = aligned(m, 250)
        else:
            s = self.net
            c = s.conv(cnn_input(w).to(self.device, s.dt))
            y = beats(beats_mel(w).to(self.device, s.dt), s.enc, s.bias)
            i = torch.floor((torch.arange(156) + 0.5) * y.shape[1] / 156).long()
            joint = dense(
                torch.cat([c, y.index_select(1, i.to(self.device))], -1), s.w, "cat_tf"
            )
            h, _ = s.rnn(joint.float().cpu())
            z = aligned(torch.cat([c.float().cpu(), h], dim=-1), 250)
        return z.contiguous().numpy()


DIMS = {"de12": 768, "as12": 768, "cp12": 640, "mel12": 128}


def tracks(p, key):
    n = index(p)["files"][-1][-1]
    f = CACHE / p / (key + ".bin")
    assert f.stat().st_size == n * DIMS[key] * 2
    return np.memmap(f, mode="r", dtype="f2", shape=(n, DIMS[key]))


def extract(parts, keys, assets, device):
    for k in keys:
        if k == "de12":
            from flex12 import extract as flex

            flex(parts, k, assets, device, 14, 4)
            continue
        net = Hidden(k, assets, device)
        for p in parts:
            save_tracks(net, k, p, 6 if k != "mel12" else 14)
            arr = tracks(p, k)
            assert np.isfinite(arr[::16]).all()
        del net
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+")
    parser.add_argument("--keys", nargs="+", default=["as12", "cp12", "mel12"])
    parser.add_argument("--assets", type=Path, default=Path("models"))
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    torch.set_num_threads(2)
    extract(a.parts, a.keys, a.assets, a.device)
