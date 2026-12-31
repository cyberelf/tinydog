"""Blind inference on both partitions. This step does not import training targets."""

import json

import torch
from confirm import score_clip, strength
from decode_events import decode, evidence, models
from events import clips
from frames import CACHE, ROOT
from freeze import verify


def choices(kind, part):
    return {
        k: v["cfg"]
        for k, v in json.loads((ROOT / "results" / f"{kind}_{part}.json").read_text())[
            "models"
        ].items()
    }


def predict(part, branch, dev):
    nets = models(branch)
    smooth = choices("choice", dev)
    proposal = choices("confirm", dev)
    result = []
    for c in clips(part):
        logits, _ = evidence(c, nets)
        pred = {k: decode(logits, cfg, c.duration) for k, cfg in smooth.items()}
        scored = score_clip(c, nets, proposal.values())
        for (key, cfg), cand in zip(proposal.items(), scored, strict=True):
            pred[key] = [
                iv for iv, s, f in cand if strength(s, f, cfg["mix"]) >= cfg["cut"]
            ]
        result.append([c.name, c.samples, pred])
    path = CACHE / part / "predictions.json"
    path.write_text(json.dumps(result, allow_nan=False))
    print("predicted", part, len(result), flush=True)


if __name__ == "__main__":
    verify()
    torch.set_num_threads(2)
    predict("fresh", "room", "cal")
    predict("test", "strong", "valid")
