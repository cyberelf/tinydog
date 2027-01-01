"""Download just the selected development clips and pin the audio manifest."""

import argparse
import hashlib
import io
import json
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import soundfile as sf
from choose90 import META, digest, save
from fsd90 import BASE, CLIPS, LOCAL, RES
from inventory90 import manifest

LOCAL_DATA = threading.local()


def verify(b, info):
    if [len(b), zlib.crc32(b)] != info:
        raise ValueError("differs from original archive")
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("not WAV")
    m = sf.info(io.BytesIO(b))
    if m.frames < 1 or m.channels != 1 or m.samplerate < 16000:
        raise ValueError("unexpected format")
    return [hashlib.sha256(b).hexdigest(), m.samplerate, m.frames]


def download(name, archive):
    file = CLIPS / (name + ".wav")
    if file.is_file():
        return verify(file.read_bytes(), archive)
    if not hasattr(LOCAL_DATA, "session"):
        LOCAL_DATA.session = requests.Session()
    error = ""
    for attempt in range(6):
        try:
            url = BASE + file.name
            r = LOCAL_DATA.session.get(url, timeout=(15, 45))
            if r.status_code == 429:
                time.sleep(max(5, min(120, int(r.headers.get("Retry-After", "45")))))
                continue
            r.raise_for_status()
            b = r.content
            info = verify(b, archive)
            buf = file.with_suffix(".part")
            buf.write_bytes(b)
            buf.replace(file)
            return info
        except (requests.RequestException, ValueError, RuntimeError) as e:
            error = type(e).__name__
            if isinstance(e, requests.HTTPError):
                error += " " + str(e.response.status_code)
            time.sleep(1.7**attempt)
    raise ValueError(error or "rate limit")


def collect(workers):
    CLIPS.mkdir(parents=True, exist_ok=True)
    rows = json.loads(META.read_text())
    if digest(rows) != json.loads((RES / "selection90.json").read_text())["digest"]:
        raise ValueError("order")
    names = [r["name"] for r in rows]
    directory = manifest()
    result = {}
    fails = []
    with ThreadPoolExecutor(workers) as pool:
        pending = {pool.submit(download, n, directory[n + ".wav"]): n for n in names}
        for j, t in enumerate(as_completed(pending)):
            n = pending[t]
            try:
                result[n] = t.result()
            except ValueError as err:
                fails.append(n)
                if len(fails) <= 6:
                    print("failure", str(err)[:32], flush=True)
            if j < 2 or (j + 1) % 80 == 0 or j + 1 == len(names):
                print(
                    "complete",
                    len(result),
                    "failed",
                    len(fails),
                    "of",
                    len(names),
                    time.strftime("%T"),
                    flush=True,
                )
    (LOCAL / "failed.json").write_text(json.dumps(fails))
    if fails:
        raise ValueError("partial run, retry")
    save(LOCAL / "audio.json", result)
    save(
        RES / "audio90.json",
        dict(
            files=len(result),
            archive_verified=len(result),
            over_30_seconds=sum(v[2] > 30 * v[1] for v in result.values()),
            digest=digest(result),
            duration=sum(result[n][2] / result[n][1] for n in names),
            rates=sorted(set(v[1] for v in result.values())),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    collect(ap.parse_args().workers)
