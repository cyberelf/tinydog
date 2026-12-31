"""Check the WAV command path against the sealed corpus, including gate recovery."""

import numpy as np
from audio4 import R
from freeze import blend
from infer import detect
from support import MODES, check_frozen

cfg = check_frozen()
z = dict(np.load(R / "test_scores.npz"))
paths = z["paths"]
for kind, r in [("mel", 990), ("raw", 1000)]:
    keep = z[kind] >= cfg["gates"][kind][str(r)]["cut"]
    picks = np.unique(paths[~keep])
    selected = list(picks[:2]) + [paths[-1]]
    for i, path in enumerate(selected):
        mask = paths == path
        mode = MODES[i]
        fusion = r == 990
        g, flag, q, bit = detect(path, mode, kind, r, fusion)
        assert np.array_equal(g, z[kind][mask])
        assert np.array_equal(flag, keep[mask])
        assert np.array_equal(q[flag], z[mode][mask][flag])
        if fusion:
            param = cfg["networks"][mode][kind]["fused"]
            expect = blend(z[mode][mask], g, param["alpha32"]) >= param["cut32"]
        else:
            expect = z[mode + "_base"][mask]
        assert np.array_equal(bit, flag & expect)
        print(kind, r, mode, len(g), int((~flag).sum()), "ok", flush=True)
