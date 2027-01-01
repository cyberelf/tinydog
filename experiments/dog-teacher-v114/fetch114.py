"""Read only DataSED members with both label sets and no music tag."""

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import soundfile as sf
from archive71 import directory, extract, tables
from pool71 import DOG, file, groups, labels, selected
from scipy.signal import resample_poly


def pools():
    p, q = labels()
    eligible = sorted(
        k for k in p.keys() & q.keys() if all(c != "Music" for c, *_ in p[k] + q[k])
    )
    positive = selected()
    control = sorted(set(eligible) - set(positive))
    if (len(positive), len(control)) != (51, 608):
        raise ValueError("unexpected DataSED population")
    if any(c == DOG for k in control for c, *_ in p[k] + q[k]):
        raise ValueError("inconsistent control labels")
    return {"event": positive, "background": control}


def partitions(rows, names, limit=80_000_000):
    for run in groups(rows, names):
        part = []
        for k in run:
            if part and rows[k][1] - rows[part[0]][0].header_offset > limit:
                yield part
                part = []
            part.append(k)
        if part:
            yield part


def retry(request):
    for trial in range(7):
        try:
            return request()
        except requests.HTTPError as e:
            if e.response.status_code not in (429, 500, 502, 503, 504) or trial == 6:
                raise
            wait = max(
                int(e.response.headers.get("Retry-After") or 0), 2 ** (trial + 1)
            )
            print("HTTP", e.response.status_code, "backoff", wait, flush=True)
            time.sleep(wait)


def download(part, workers=1):
    rows = retry(directory)
    keys = pools()[part]
    todo = [k for k in keys if not file(k).exists()]

    def save_group(group):
        for k, buf in retry(lambda: list(extract(rows, group))):
            x, sr = sf.read(io.BytesIO(buf), always_2d=True, dtype="float32")
            if not np.isfinite(x).all() or sr != 44100 or len(x) < sr:
                raise ValueError("audio")
            y = resample_poly(x.mean(1), 160, 441).astype("<f4")
            tmp = file(k).with_suffix(".partial")
            with tmp.open("wb") as out:
                np.save(out, y, allow_pickle=False)
            tmp.replace(file(k))
        return len(group)

    done = len(keys) - len(todo)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count in pool.map(save_group, partitions(rows, todo)):
            done += count
            print(part, done, len(keys), time.strftime("%T"), flush=True)
    print(part, "done", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("parts", choices=["tables", "event", "background"], nargs="+")
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = cli.parse_args()
    for name in args.parts:
        if name == "tables":
            retry(tables)
        else:
            download(name, args.workers)
