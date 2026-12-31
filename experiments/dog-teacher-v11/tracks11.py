"""Soft activity, complete event verification and audio-only window descriptors."""

import json
from pathlib import Path

import numpy as np
import torch
from cache11 import CACHE, index
from confirm import bounds, candidates, strength
from decode_events import models
from events import Clip, matrix
from frames import SOURCES
from tables11 import (
    additional,
    clip_features,
    context_features,
    dense_features,
    layout,
    maps,
)


def new_tags(part):
    files = index(part)["files"]
    groups = layout(files)[0]
    raw = [v.astype("f") for v in maps(part, ["m2d", "asit", "asbeats"])]
    combined = np.mean(raw, axis=0)
    cues = np.column_stack(
        [
            np.column_stack(
                [
                    combined[:, i:j].max(1)
                    for i, j in [(1, 4), (4, 7), (10, 12), (21, 24), (24, 28), (28, 32)]
                ]
            ),
            combined[:, 7],
            combined[:, 20],
            combined[:, 26],
        ]
    )
    broad = dense_features(combined, files)
    top = dense_features(cues, files)[:, : cues.shape[1]]
    seq = additional(files, raw)
    z = np.column_stack(
        [broad, top, seq, context_features(top, groups), clip_features(top, groups)]
    )
    np.save(CACHE / part / "additional.npy", z.astype("f"))
    return z


def soft(clip, models, cfg):
    with torch.no_grad():
        inp = torch.from_numpy(clip.x.astype("f"))[None]
        states = [net.encode(inp, torch.ones(1, clip.n, 1)) for net in models]
        frame = torch.stack([r[1] for r in states]).mean(0)[0].numpy()
        from events import pool_matrix

        grids = [cfg, dict(cfg, edge=-0.75), dict(cfg, edge=0.2, minframes=2, gap=3)]
        proposals = sorted({s for c in grids for s in candidates(clip, frame, c)})
        strength_map = np.full(clip.n, -8.0)
        events = []
        for j in range(0, len(proposals), 32):
            spans = proposals[j : j + 32]
            pool = torch.from_numpy(pool_matrix(spans, clip.n))[None]
            pred = (
                torch.stack(
                    [
                        net.segments(h, pool)
                        for net, (h, _) in zip(models, states, strict=True)
                    ]
                )
                .mean(0)[0]
                .tolist()
            )
            for iv, logit in zip(spans, pred, strict=True):
                area = slice(*bounds(iv, clip.n))
                q = frame[area]
                ss = strength(logit, 0.6 * q.mean() + 0.4 * q.max(), cfg["mix"])
                strength_map[area] = np.maximum(strength_map[area], ss)
                if ss >= cfg["cut"] and iv in candidates(clip, frame, cfg):
                    events.append(iv)
    return np.column_stack([frame, strength_map]), events


def event_scores(part, kind, root):
    if kind not in ("room", "strong"):
        raise ValueError(kind)
    key = "cal" if kind == "room" else "valid"
    cfg = json.loads((root / "results" / ("confirm_" + key + ".json")).read_text())[
        "models"
    ]["confirmed"]["cfg"]
    nets = models(kind, root)
    files = index(part)["files"]
    v = dict(zip(SOURCES, maps(part, SOURCES), strict=True))
    energy = np.fromfile(CACHE / part / "energy.bin", dtype="f").reshape(-1, 4)
    records = []
    hard = []
    from targets import wins

    for name, n, i, j in files:
        e = energy[i:j]
        obs = matrix({k: z[i:j] for k, z in v.items()}, e)
        raw, spans = soft(Clip(name, n, obs, e), nets, cfg)
        records.append(raw)
        hard.append(wins(spans, n))
    z = dense_features(np.vstack(records), files)
    out = np.column_stack([z, np.concatenate(hard)])
    np.save(CACHE / part / ("event_" + kind + ".npy"), out)
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+")
    p.add_argument("--v10", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    for part in a.parts:
        if a.v10:
            src = "room" if part in ("cal", "fresh") else "strong"
            out = event_scores(part, src, a.v10)
            if part in ("cal", "valid"):
                from learning import display, report, stats, training_truth

                y = training_truth(part)
                print(part, "hard", report(y, out[:, -1] == 1), flush=True)
                for k in range(6):
                    display(part + " " + str(k), stats(out[:, k], y))
        else:
            print(part, new_tags(part).shape, flush=True)
