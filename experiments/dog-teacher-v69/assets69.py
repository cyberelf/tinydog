"""Pinned AudioSep pretrained parameters. Never emit waveforms or transcripts."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES, MODELS = ROOT / "results", ROOT / "models"
PROJECT = "spaces/Audio-AGI/AudioSep"
REV = "0807a713283035d8b0d0628f1b8e3d6580459f7b"
NET = "audiosep_base_4M_steps.ckpt"
FILES = {
    NET: (
        1264844076,
        "f8cda01bfd0ebd141eef45d41db7a3ada23a56568465840d3cff04b8010ce82c",
    )
}


def check(f, k):
    n, h = FILES[k]
    if f.stat().st_size != n:
        raise ValueError("length")
    with f.open("rb") as b:
        if hashlib.file_digest(b, "sha256").hexdigest() != h:
            raise ValueError("digest")
    return f


def load(folder, k):
    from torch import load as state

    path = check(folder / k, k)
    return state(path, map_location="cpu", weights_only=True, mmap=True)


def fetch(folder, k):
    import requests

    path = folder / k
    if path.is_file():
        return check(path, k)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    url = f"https://huggingface.co/{PROJECT}/resolve/{REV}/checkpoint/{k}"
    size = FILES[k][0]
    for attempt in range(6):
        start = tmp.stat().st_size if tmp.exists() else 0
        if start == size:
            break
        if start > size:
            raise ValueError("invalid partial file")
        headers = {"Range": f"bytes={start}-{size - 1}"} if start else {}
        try:
            with requests.get(
                url + "?download=true&retry=" + str(attempt),
                stream=True,
                headers=headers,
                timeout=(20, 160),
            ) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if r.headers["Content-Range"] != f"bytes {start}-{size - 1}/{size}":
                        raise ValueError("resume mismatch")
                elif r.status_code == 200:
                    start = 0
                else:
                    raise ValueError("http status")
                with tmp.open("ab" if start else "wb") as b:
                    for i, block in enumerate(r.iter_content(1 << 20)):
                        b.write(block)
                        if i % 128 == 0:
                            print(k, attempt, start, i, flush=True)
        except requests.RequestException as e:
            print("interrupted", type(e).__name__, flush=True)
            if attempt == 5:
                raise
    check(tmp, k)
    tmp.replace(path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=Path("models/sep69"))
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    k = NET
    print(fetch(a.assets, k), flush=True)
    if a.inspect:
        obj = load(a.assets, k)
        print(list(obj)[:12])
        d = obj.get("state_dict", obj)
        print(len(d), list(d)[:4], list(d)[-4:])
