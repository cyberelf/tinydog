"""Retrieve only hashes pinned by the published teacher and its data manifest."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("DOG_V3", HERE.parent / "dog-teacher-v3")).resolve()
if not (BASE / "selection.json").is_file():
    raise FileNotFoundError("Set DOG_V3 to the unpacked dog-teacher-v3 directory.")


def use_teacher():
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))


def fetch(part):
    use_teacher()
    from data import read

    if part in ("valid", "test"):
        from fetch import fetch as get

        code = {"valid": "6", "test": "-1"}[part]
        rows = [
            r
            for r in read("sources.csv")
            if r["split"] == code and r["path"].endswith(".wav")
        ]
        assert len(rows) == {"valid": 200, "test": 345}[part]
        get(
            next(
                r
                for r in read("sources.csv")
                if r["path"].endswith("/" + part + ".tsv")
            )
        )
        with ThreadPoolExecutor(10) as pool:
            for j, _ in enumerate(pool.map(get, rows), 1):
                if not j % 100 or j == len(rows):
                    print(part, j, "verified", flush=True)
    elif part == "cal":
        from newdata import fetch as get

        get("real")
    else:
        raise ValueError(part)


def records(part):
    use_teacher()
    import hashlib

    import numpy as np
    from blind import signal
    from data import R, read
    from scene import stream, waveform_id

    with np.load(R / (part + "_scores.npz")) as meta:
        names = list(dict.fromkeys(meta["paths"].tolist()))
    if part in ("valid", "test"):
        expected = {a["path"]: a["sha256"] for a in read("sources.csv")}
        items = {}
        for name in names:
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected[name]
            items[name] = signal(Path(name))
    elif part == "cal":
        expected = {
            a["path"]: a["sha256"] for a in read("partitions.csv") if a["split"] == part
        }
        items = {}
        for name, x in stream("real"):
            if name in expected:
                assert waveform_id(x) == expected[name] and name not in items
                items[name] = x
    else:
        raise ValueError(part)
    assert set(items) == set(names)
    return {name: items[name] for name in names}


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, sys.argv[1:] or ["valid", "cal", "test"]))
