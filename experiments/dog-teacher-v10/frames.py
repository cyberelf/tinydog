"""V10. The feature pass only reads waveforms. Global outputs are on a 40 ms grid."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

SR = 16000
HOP = 640
BLOCK = 250
ROOT = Path(__file__).resolve().parent
CACHE = Path("cache10")
PARTS = ("room", "cal", "strong", "valid", "fresh", "test")
SOURCES = ("atst", "passt", "cp_atst", "cp_passt", "mn10", "mn40")


def grid(w):
    n = (len(w) + HOP - 1) // HOP
    if n < 1:
        raise ValueError("empty waveform")
    for start in range(0, max(1, n - 50), 200):
        left = start + (25 if start else 0)
        right = n if start + BLOCK >= n else start + 225
        chunk = w[start * HOP : (start + BLOCK) * HOP]
        yield (
            np.pad(chunk, (0, BLOCK * HOP - len(chunk))),
            slice(left, right),
            slice(left - start, right - start),
        )


def acoustic(w):
    # Short-time RMS in dBFS at 10 ms steps. Auxiliary cues and candidate boundaries only.
    p = np.pad(w.astype("d"), (80, (-len(w) - 80) % 160 + 160))
    p = (p**2).reshape(-1, 160).mean(1)
    db = 10 * np.log10(gaussian_filter1d((p[:-1] + p[1:]) * 0.5, 1.7) + 1.0e-10)
    n = (len(w) + HOP - 1) // HOP
    db = np.pad(db[: 4 * n], (0, max(0, 4 * n - len(db))), mode="edge")
    return np.clip(db, -90, 1).astype("f").reshape(n, 4)


class Net:
    def __init__(self, name, device, assets):
        self.name = name
        if name.startswith("cp_"):
            from specialist import Specialist

            self.net = Specialist(name[3:], device)
        elif name.startswith("mn"):
            from mobile import MultiScale

            self.net = MultiScale(Path(assets) / "eff" / (name + ".pt"), device)
        else:
            from backbone import Encoder

            self.net = Encoder(name, device)

    def __call__(self, x):
        import torch

        with torch.inference_mode():
            if self.name.startswith("cp_"):
                y = self.net(x, None)[self.name[3:]][:, :, [4, 2, 8]]
                return (
                    torch.nn.functional.interpolate(
                        torch.from_numpy(y).transpose(1, 2),
                        size=BLOCK,
                        mode="linear",
                        align_corners=False,
                    )
                    .transpose(1, 2)
                    .numpy()
                )
            if self.name.startswith("mn"):
                y = self.net.frames(x)
                ids = [*range(72, 86), 41, 43, 45, 46, 0]
                # Classify short and medium spans separately before interpolation.
                ps = []
                for size in (1, 5):
                    q = torch.nn.functional.avg_pool1d(
                        y.transpose(1, 2), size, 1, size // 2, count_include_pad=False
                    ).transpose(1, 2)
                    p = (
                        self.net.classify(q)
                        .cpu()[:, :, ids]
                        .clip(0.0001, 0.9999)
                        .logit()
                    )
                    ps.append(
                        torch.nn.functional.interpolate(
                            p.transpose(1, 2),
                            size=BLOCK,
                            mode="linear",
                            align_corners=False,
                        ).transpose(1, 2)
                    )
                return torch.cat(ps, dim=2).numpy()
            return self.net(x)


def make_pcm(part):
    from extract import records

    z = CACHE / part
    z.mkdir(exist_ok=True, parents=True)
    info = []
    chunks = []
    i = 0
    with (z / "pcm.bin").open("wb") as pcm, (z / "energy.bin").open("wb") as e:
        for key, w in records(part):
            db = acoustic(w)
            info.append([key, len(w), i, i + len(db)])
            db.tofile(e)
            tail = 0
            for clip, g, slot in grid(w):
                assert tail == g.start
                chunks.append([i + g.start, i + g.stop, slot.start, slot.stop])
                clip.tofile(pcm)
                tail = g.stop
            assert tail == len(db)
            i += len(db)
    assert (
        len(info)
        == dict(room=886, cal=591, strong=1268, valid=200, fresh=997, test=345)[part]
    )
    (z / "manifest.json").write_text(json.dumps(dict(files=info, chunks=chunks)))
    print(part, len(info), "files", i, "frames", len(chunks), "blocks", flush=True)


def run(part, net, batch):
    z = CACHE / part
    index = json.loads((z / "manifest.json").read_text())
    w = np.memmap(z / "pcm.bin", mode="c", dtype="f").reshape(-1, HOP * BLOCK)
    assert len(w) == len(index["chunks"])
    start = time.time()
    out = z / (net.name + ".bin")
    if out.exists():
        return
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as f:
        for i in range(0, len(w), batch):
            pred = net(w[i : i + batch])
            if (
                pred.shape[:2] != (min(batch, len(w) - i), BLOCK)
                or not np.isfinite(pred).all()
            ):
                raise ValueError(net.name)
            for m, (a, b, j, k) in enumerate(index["chunks"][i : i + batch]):
                assert b - a == k - j
                pred[m, j:k].astype("f2").tofile(f)
    tmp.rename(out)
    print(part, net.name, "%.1fs" % (time.time() - start), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=PARTS)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="+", choices=SOURCES, default=SOURCES)
    ap.add_argument("--pcm-only", action="store_true")
    arg = ap.parse_args()
    for part in arg.parts:
        if not (CACHE / part / "manifest.json").exists():
            make_pcm(part)
    if not arg.pcm_only:
        for key in arg.only:
            if all((CACHE / p / (key + ".bin")).exists() for p in arg.parts):
                continue
            net = Net(key, arg.device, arg.assets)
            for part in arg.parts:
                run(part, net, 6 if key == "mn40" else 14)
            del net
