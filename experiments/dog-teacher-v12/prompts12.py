"""Prepare text queries once, offline, from pinned CLAP weights and tokenization."""

import argparse
from pathlib import Path

import torch
from canine import read_ckpt
from fit12 import M

SOURCE = "laion/clap-htsat-unfused"
REV = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
HASH = "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb"
# The first set uses the AudioSet ontology. The remaining phrase probes test
# alternative wordings and potential distractors without a change of benchmark labels.
WORDS = (
    "Dog",
    "Bark",
    "Whimper (dog)",
    "Pant (dog)",
    "Howl",
    "Growling",
    "Cat",
    "Speech",
    "Bow-wow",
    "Yip",
    "Puppy whining",
    "Dog barking",
    "Dog growling",
    "Dog panting",
    "Dog licking",
    "Dog howling",
    "Dog breathing",
    "Dog whining",
    "Animal",
    "Domestic animals, pets",
    "Meow",
    "Caterwaul",
    "Crying, sobbing",
    "Baby cry, infant cry",
    "Laughter",
    "Screaming",
    "Shout",
    "Child speech, kid speaking",
    "Pant",
    "Whimper",
    "Snoring",
    "Cough",
)


@torch.inference_mode()
def build(folder, path):
    from transformers import (
        ClapTextConfig,
        ClapTextModelWithProjection,
        RobertaTokenizerFast,
    )

    cfg = ClapTextConfig.from_pretrained(folder / "clap", local_files_only=True)
    weights = read_ckpt(folder / "clap.bin", HASH)
    tokenizer = RobertaTokenizerFast.from_pretrained(
        folder / "clap", local_files_only=True
    )
    tokenizer.model_max_length = 512
    state = {
        k: w
        for k, w in weights.items()
        if k.startswith(("text_model.", "text_projection."))
    }
    # Recent models also store constant position and segment buffers.
    net = ClapTextModelWithProjection(cfg)
    for k, v in net.state_dict().items():
        if k.endswith(("token_type_ids", "position_ids")):
            state.setdefault(k, v)
    net.load_state_dict(state, strict=True, assign=True)
    net.eval()
    names = ["The sound of " + w.capitalize() for w in WORDS]
    encoded = tokenizer(names, return_tensors="pt", padding=True)
    q = net(**encoded).text_embeds.detach().float().contiguous()
    assert q.shape == (len(names), 512) and torch.isfinite(q).all()
    single = net(**tokenizer(names[0], return_tensors="pt")).text_embeds
    torch.testing.assert_close(single, q[:1], rtol=1e-4, atol=1e-4)
    print(tuple(q.shape), q.norm(dim=-1).tolist()[:4], flush=True)
    torch.save(dict(words=WORDS, projection=q, sha256=HASH), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=Path("models"))
    parser.add_argument("--path", type=Path, default=M / "text12.pt")
    a = parser.parse_args()
    torch.set_num_threads(3)
    build(a.assets, a.path)
