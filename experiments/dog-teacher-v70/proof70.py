"""Compare independent features, neural activations and final scores against ATST-SED."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from assets70 import RES
from atst70 import Net, features, read
from learning import save
from torchaudio.transforms import AmplitudeToDB


def reference(root, state, x):
    import runpy

    from desed_task.dataio.datasets_atst_sed import ATSTTransform, MinMax, SEDTransform
    from desed_task.nnet.atst.atst_model import ATST
    from desed_task.nnet.CRNN_e2e import CRNN

    TorchScaler = runpy.run_path(str(root / "desed_task/utils/scaler.py"))[
        "TorchScaler"
    ]

    config = yaml.safe_load((root / "train/confs/stage2.yaml").read_text())
    # No intermediate checkpoint required. All parameters are set by strict load.
    with patch.object(ATST, "load_atst", return_value=None):
        model = CRNN(
            **config["net"],
            unfreeze_atst_layer=config["opt"]["tfm_trainable_layers"],
            atst_dropout=0.0,
        )
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    saved = []
    for layer in (model.cnn, model.atst_frame, model.rnn):
        layer.register_forward_hook(lambda m, i, z: saved.append(z.detach()))
    s = SEDTransform(config["feats"])
    a = ATSTTransform()
    tr = TorchScaler("instance", config["scaler"]["normtype"], config["scaler"]["dims"])
    db = AmplitudeToDB(stype="amplitude")
    db.amin = 1.0e-5
    box = AmplitudeToDB(stype="power", top_db=80)
    prefer = MinMax(min=-79.6482, max=50.6842)
    c = torch.cat([tr(db(s(row[None])).clamp(-50, 80)) for row in x])
    u = torch.cat([prefer(box(a(row[None])).clamp(-50, 80)) for row in x])
    z, q = model(c, u)
    return (
        c.transpose(1, 2)[:, None],
        u[:, None],
        z.transpose(1, 2),
        q,
        saved[0].squeeze(-1).transpose(1, 2),
        saved[1].transpose(1, 2),
        saved[2],
    )


def error(a, b):
    if a.shape != b.shape:
        raise ValueError((a.shape, b.shape))
    return dict(
        maximum=float(torch.max(abs(a - b))),
        relative=float(torch.linalg.norm(a - b) / torch.linalg.norm(a)),
    )


@torch.inference_mode()
def proof(args):
    w = read(args.assets)
    torch.manual_seed(70)
    x = torch.randn(3, 160000) * torch.tensor([0.1, 0.00015, 0.022])[:, None]
    t = torch.arange(160000) / 16000.0
    x[2] += (
        0.24
        * torch.sin(1850 * t + 280 * t.square())
        * torch.exp(-(((t - 4.49) / 0.25) ** 2))
    )
    ref = reference(args.root, w, x)
    reports = {}
    for device in args.devices:
        net = Net(w, device)
        a, b = features(x)
        z, q, c, emb, r = net.forward(x)
        outputs = (a, b, z.sigmoid(), q, c, emb, r)
        result = {
            k: error(expected, actual)
            for k, expected, actual in zip(
                ("sed", "atst", "frame", "scene", "cnn", "embedding", "gru"),
                ref,
                outputs,
                strict=True,
            )
        }
        print(device, result, flush=True)
        reports[device] = result
        if result["frame"]["maximum"] > 1.0e-3 or not np.isfinite(
            result["scene"]["maximum"]
        ):
            raise ValueError("parity")
    save(reports, RES / "parity70.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    torch.set_num_threads(2)
    proof(ap.parse_args())
