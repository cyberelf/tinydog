"""Raw waveform features only. No prior scores, embeddings or teacher labels."""

import hashlib
from functools import lru_cache

import numpy as np
from prep import metadata
from prepare6 import index
from targets import refs

TRAIN = ("train", "room", "extra", "mix", "cats")


def dev_group(group):
    return (
        int.from_bytes(hashlib.sha256(str(group).encode()).digest()[:4], "little") % 5
        == 1
    )


@lru_cache
def part(key):
    v = index(key)
    if key == "valid":
        v["y"], v["duration"], _ = refs(key)
        return v
    assert key in TRAIN
    y = v["tags"]
    r = v["right"]
    frames_labs = np.hstack([y[r - 1], y[r]])
    v["y"] = frames_labs.max(1) > 0
    assert np.array_equal(v["y"], metadata(key)["frames"].max(1) > 0)
    v["duration"] = frames_labs.sum(1) / 50
    groups = v["groups"]
    if key in ("train", "room"):
        held = {k for k in set(groups) if dev_group(k)}
        blocked = np.isin(groups, list(held))
    elif key in ("mix", "cats"):
        m = metadata(key)
        blocked = []
        for row in m["source"]:
            a, b = str(row).split("|")
            blocked.append(
                dev_group(b[1:12])
                or (key == "mix" and dev_group(a.split("/")[1].split("+")[0]))
            )
        blocked = np.array(blocked)[m["ix"][:, 0]]
    else:
        blocked = np.zeros(len(groups), bool)
    v["blocked"] = blocked
    v["dev"] = blocked if key in ("train", "room") else np.zeros(len(groups), bool)
    v["mask"] = np.zeros(len(y), bool)
    for k in (0, 1):
        v["mask"][r - k] = ~blocked
    return v
