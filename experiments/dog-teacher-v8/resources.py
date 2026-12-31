"""Explicit local download of the extra public research artifacts, with integrity checks."""

from pathlib import Path
import hashlib
import requests
import tempfile

AS = "https://storage.googleapis.com/us_audioset/youtube_corpus/strong/"
MN = "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/"
FILES = {
    "yamnet.h5": (
        "https://storage.googleapis.com/audioset/yamnet.h5",
        "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744",
    ),
    "eff/mn10.pt": (
        MN + "mn10_as_mAP_471.pt",
        "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e",
    ),
    "eff/mn40.pt": (
        MN + "mn40_as_mAP_484.pt",
        "09624dca1c53128255c65c5a52ff49ae91bb01fe17f0e13b3c3a0c9f24a8478b",
    ),
    "audioset_train_strong.tsv": (
        AS + "audioset_train_strong.tsv",
        "29e4646c847c0285cde744cf884843de1fbb647fc24762eb2b244628d276c92b",
    ),
    "audioset_eval_strong.tsv": (
        AS + "audioset_eval_strong.tsv",
        "ffda064647a3e7c7eb473d5fcde944f4800c5ce3a7c1f3dfcf131b95dcd30f60",
    ),
    "mid_to_display_name.tsv": (
        AS + "mid_to_display_name.tsv",
        "6aeaa2144223933eab75566ca478366ad80e59f381611e308cbe536913d7ddf7",
    ),
}


def verify(p, expected):
    with p.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected content for {p}")


def fetch(name):
    url, digest = FILES[name]
    path = Path(name)
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            temp = Path(d) / "transfer"
            with (
                requests.get(url, stream=True, timeout=(20, 90)) as response,
                temp.open("wb") as f,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(1024**2):
                    f.write(chunk)
            verify(temp, digest)
            temp.rename(path)
    verify(path, digest)
    print("Verified", path)


if __name__ == "__main__":
    for name in FILES:
        fetch(name)
