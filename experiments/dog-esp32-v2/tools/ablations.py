"""Control runs using the V1 classifier on V2 feature maps."""

import json

from context import ROOT, train


def run(k, past, expert, hard, shift):
    tag = "ref" if not hard else "alt"
    train(
        k,
        past=past,
        weak=True,
        expert=expert,
        shift=shift,
        suffix=tag,
        n_epoch=12,
        hard=hard,
    )
    name = (
        f"ctx{k}p{past}f0w"
        + (expert if expert != "joint" else "")
        + tag
        + ("a" if shift else "")
    )
    file = ROOT / (name + ".json")
    cfg = json.loads(file.read_text())
    cfg.update(mode="linear", kd=0, hard=hard)
    file.write_text(json.dumps(cfg, indent=2))
