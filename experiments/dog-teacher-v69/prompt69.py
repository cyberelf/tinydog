"""Evaluate the text encoder embedded in the AudioSep checkpoint once per prompt."""

import argparse
from pathlib import Path

import numpy as np
import torch
from assets69 import MODELS, NET, load
from torch import nn
from torch.nn.functional import normalize
from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

TEXT = (
    "A dog barking",
    "A dog",
    "A person speaking",
    "A dog whimpering",
    "A cat meowing",
)


def select(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


@torch.inference_mode()
def questions(folder, w):
    tok = RobertaTokenizerFast.from_pretrained(folder / "clap", local_files_only=True)
    cfg = RobertaConfig(
        vocab_size=50265,
        max_position_embeddings=514,
        type_vocab_size=1,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        layer_norm_eps=1.0e-5,
    )
    encoder = RobertaModel(cfg).eval()
    net = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 512)).eval()
    stem = select(w, "query_encoder.model.text_branch.")
    for k in ("embeddings.position_ids", "embeddings.token_type_ids"):
        if k not in encoder.state_dict():
            stem.pop(k, None)
    encoder.load_state_dict(stem, strict=True, assign=True)
    net.load_state_dict(
        select(w, "query_encoder.model.text_projection."), strict=True, assign=True
    )

    def embed(n):
        token = tok(
            list(TEXT),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=n,
        )
        return normalize(net(encoder(**token).pooler_output), dim=-1)

    # Check that discarding padding would not change the prompts.
    full = embed(512)
    diff = (full - embed(36)).abs().max().item()
    print("padding", diff)
    assert diff < 2.0e-4 and full.shape == (len(TEXT), 512)
    print((full @ full.T).numpy().round(3))
    return full.numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models"))
    a = ap.parse_args()
    torch.set_num_threads(2)
    state = load(a.assets / "sep69", NET)["state_dict"]
    for pre in ("ss_model.base.", "ss_model.film.", "query_encoder.model.text_"):
        print(
            pre,
            len(select(state, pre)),
            list(select(state, pre))[:3],
            list(select(state, pre))[-3:],
        )
    q = questions(a.assets, state)
    np.savez(MODELS / "text69.npz", queries=q, labels=np.array(TEXT))
