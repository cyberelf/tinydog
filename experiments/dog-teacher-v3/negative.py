"""One active 2 s span from each remaining non-dog training recording. Never use held-out videos."""

import numpy as np

from data import ROOT, read, write
from scene import labels, seed, stream, targets, video, waveform_id


def main():
    known = read("partitions.csv")
    vids = {r["video"] for r in known}
    sig = {r["sha256"] for r in known}
    vids.update(
        r["path"].split("+")[1] for r in read("sources.csv") if "+" in r["path"]
    )
    vids.update(p[:11] for p in np.load(ROOT / "v2/desed_raw.npz")["paths"])
    annotations = labels("train/audioset_strong.tsv")
    pcm = []
    paths = []
    ts = []
    audit = []
    for name, w in stream("real"):
        v = video(name)
        if (
            v in vids
            or waveform_id(w) in sig
            or len(w) < 32000
            or seed("cal3" + v) % 6 == 0
        ):
            continue
        ev = annotations[name]
        if any(k in ("Dog", "Cat") for _, _, k in ev):
            continue
        ids = np.arange(0, len(w) - 31999, 8000)
        # Vary the crop within the more active half of each recording.
        energy = np.array([np.sum(w[i : i + 32000] ** 2) for i in ids])
        keep = ids[energy >= np.median(energy)]
        start = int(keep[seed("neg3" + v) % len(keep)])
        for j in [start, start + 8000, start + 16000]:
            pcm.append(w[j : j + 16000].copy())
            ts.append(targets(ev, j / 16000))
            paths.append(name)
        audit.append({"path": name, "offset": start, "sha256": waveform_id(w)})
    np.save("extra_pcm.npy", np.stack(pcm))
    np.save("extra_paths.npy", paths)
    np.save("extra_tags.npy", np.stack(ts))
    write("extra_sources.json", audit)
    print("extra", len(audit), len(paths), flush=True)


if __name__ == "__main__":
    main()
