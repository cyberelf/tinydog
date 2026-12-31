"""Activity evidence from aligned views of a waveform. No timing labels used here."""

import numpy as np
from cache11 import index
from fit12 import load
from tables11 import clip_features, compressed, context_features, layout, maps


def raw(p, enc, style):
    if style == "plain":
        return maps(p, [enc])[0][:, 768:].astype("f")
    return load(p, "mv15_" + enc + "_" + style)


def summarize(p, x):
    files = index(p)["files"]
    groups, first, last = layout(files)
    start = np.asarray([z[2] for z in files])[groups]
    at = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    odd = (np.arange(len(first)) - at[groups]) % 2
    bins = np.arange(-12, 39)[None, :] + first[:, None]
    # Interpolate the half-frame shift of odd windows. Never cross a file boundary.
    u = np.maximum(start[:, None], np.minimum(last[:, None] - 1, bins))
    v = np.maximum(start[:, None], np.minimum(last[:, None] - 1, bins + odd[:, None]))
    a = 0.5 * (x[u] + x[v])
    core = a[:, 12:37]
    high = core.max(1)
    outside = np.maximum(a[:, :12].max(1), a[:, 37:].max(1))
    return np.column_stack(
        [
            high,
            core.mean(1),
            core.std(1),
            core[:, 3:-3].max(1),
            core[:, :3].max(1),
            core[:, -3:].max(1),
            outside,
            high - outside,
            np.minimum(core[:, :12].max(1), core[:, 12:].max(1)),
            context_features(high, groups),
            clip_features(high, groups),
        ]
    ).astype("f")


def signed(x):
    base = compressed(x)
    return np.column_stack(
        [base, x[:, 1], x[:, 5], x[:, 6], x[:, 8], x[:, 13], x[:, 14], x[:, 16]]
    )


def features(p, keys, styles, kind):
    blocks = []
    bank = []
    for k in keys:
        q = [raw(p, k, s) for s in styles]
        v = np.mean(q, axis=0)
        blocks.append(summarize(p, signed(v)))
        bank += q
    if len(bank) > 1:
        x = np.stack(bank)
        blocks.append(summarize(p, signed(x.mean(0))))
        if kind in ("full", "add", "split"):
            dog = x[:, :, :8].max(2)
            blocks.append(
                summarize(
                    p,
                    np.stack(
                        (dog.max(0), dog.min(0), dog.std(0), dog[0] - dog[-1]), axis=1
                    ),
                )
            )
    if kind == "split":
        for style in styles:
            blocks.append(
                summarize(p, signed(np.mean([raw(p, k, style) for k in keys], axis=0)))
            )
    if kind == "add":
        for k in ("basic", "additional", "compact"):
            blocks.append(load(p, k))
    out = np.column_stack(blocks)
    if not np.isfinite(out).all():
        raise ValueError("non-finite view data")
    return out
