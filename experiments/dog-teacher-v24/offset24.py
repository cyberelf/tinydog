"""Independently check each short fragment on a dense, phase-sensitive time grid.
Work only from the same label-free development/test waveforms and excluded controls.
"""

import argparse
import json
import time
from collections import Counter

import numpy as np
import torch
from assets24 import RES, STORE
from brief24 import source, verify
from cache11 import waves
from corpus24 import inputs
from learning import save
from scipy.signal import butter, resample_poly, sosfilt

BANK = butter(3, [95, 850], fs=2000, btype="bandpass", output="sos")


def narrow(x):
    z = sosfilt(BANK, resample_poly(x.astype("f"), 1, 8))
    return z.astype("f")


def unit(x):
    q = x - x.mean(1, keepdims=True)
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1.0e-7)


def focus(fragment):
    # The best 64 ms is only a search template. Check the entire sound at 16 kHz.
    x = narrow(fragment)
    y = np.lib.stride_tricks.sliding_window_view(x, 128)
    power = np.sum(y * y, axis=1)
    t = int(power.argmax())
    return t * 8, x[t : t + 128]


def search(device, raw):
    starts, q = zip(*[focus(x) for k, x, c in raw], strict=True)
    a = torch.tensor(unit(np.stack(q)), device=device, dtype=torch.float16)
    print("search", a.shape, time.strftime("%T"), flush=True)
    found = []
    for p in ["valid", "test"]:
        # Gain and sign invariant. Keep the largest candidate per 8.2 s block.
        probes = 0
        covered = 0

        def process(pending):
            nonlocal probes, covered
            h = np.concatenate([np.pad(narrow(x), (0, 128)) for _, x in pending])
            pos = np.cumsum([0] + [(len(x) + 7) // 8 + 128 for _, x in pending])
            audio = [np.pad(x.astype("d"), (6000, 6000)) for _, x in pending]
            f = np.lib.stride_tricks.sliding_window_view(h, 128)
            ids = set()
            for k in range(0, len(f), 16384):
                block = unit(f[k : k + 16384])
                b = torch.tensor(block, device=device, dtype=a.dtype)
                t, u = (a @ b.T).abs().max(1)
                score = t.float().cpu().numpy()
                pick = np.flatnonzero(score > 0.765)
                where = u.cpu().numpy()[pick] + k
                fileid = np.searchsorted(pos[1:], where, side="right")
                probes += len(pick)
                covered += len(block)
                for i, loc, j in zip(pick, where, fileid, strict=True):
                    ref = pending[j][0]
                    if (i, ref) in ids:
                        continue
                    key, x, control = raw[i]
                    offset = int((loc - pos[j]) * 8 - starts[i])
                    if offset > len(pending[j][1]) - len(x) + 256 or offset < -256:
                        continue
                    v = verify(x, audio[j], offset)
                    if v is not None:
                        ids.add((i, ref))
                        found.append(
                            dict(name=key, p=p, ref=ref, score=v, control=control)
                        )

        pending = []
        for j, (_, x) in enumerate(waves(p)):
            pending.append((j, x))
            if sum(len(y) for _, y in pending) >= 16000 * 145:
                process(pending)
                pending = []
                print(p, j, probes, len(found), time.strftime("%T"), flush=True)
        if pending:
            process(pending)
        print("done", p, probes, covered, time.strftime("%T"), flush=True)
    return found


def test(device):
    raw, m = source()
    found = search(device, raw)
    save(found, STORE / "offset24.json")
    brief = json.loads((STORE / "brief24.json").read_text())
    controls = {r["name"] for r in found if r["control"]}
    combined = {r["name"] for r in found + brief if r["control"]}
    new = [r for r in found if not r["control"]]
    bad = {m[r["name"]]["dog"] for r in new}
    before = np.load(STORE / "final24.npy")
    rows, _ = inputs()
    keep = before & np.array([r["dog"] not in bad for r in rows])
    if len(controls) == 0:
        raise ValueError("positive control")
    np.save(STORE / "ready24.npy", keep)
    res = dict(
        method="2 kHz, 64 ms, absolute correlation, raw waveform verification",
        controls=sum(int(w[-1]) for w in raw),
        dense_recovered=len(controls),
        total_control_recovered=len(combined),
        linked_dogs=len(bad),
        matches=dict(Counter(z["p"] for z in new)),
        very_short=len(raw) - sum(int(w[-1]) for w in raw),
        newly_excluded=int((before & ~keep).sum()),
        kept=int(keep.sum()),
    )
    save(res, RES / "offset24.json")
    print(res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    test(ap.parse_args().device)
