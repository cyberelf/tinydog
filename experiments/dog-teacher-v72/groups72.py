"""Screen local and upstream source matches without using any event labels."""

import json
from collections import defaultdict

import numpy as np
from cache11 import CACHE, index
from clean14 import reviewed
from lock72 import PRIVATE, RAW, RES, create, digest


def memberships():
    source = json.loads((CACHE / RAW / "sources.json").read_text())
    files = index(RAW)["files"]
    if len(files) != len(source) or len(source) != 692:
        raise ValueError("size")
    links = [i for i in range(len(source))]

    def group(i):
        if links[i] != i:
            links[i] = group(links[i])
        return links[i]

    def join(i, j):
        i, j = group(i), group(j)
        links[max(i, j)] = min(i, j)

    video = {}
    known, local, cross = set(), set(), set()
    for i, (d, f) in enumerate(zip(source, files, strict=True)):
        if d["video"] not in f[0]:
            raise ValueError("source alignment")
        join(i, video.setdefault(d["video"], i))
        if d["known_pretrain"]:
            known.add(i)
        if d["seen_local"] or d["duplicate"]:
            local.add(i)
    if len(video) != 677:
        raise ValueError("sources")
    hits = defaultdict(set)
    for key in [
        "internal_duplicates14",
        "eval_duplicates14",
        "new_duplicates14",
        "external62",
    ]:
        for r in reviewed(key):
            if not (r["broad"] or abs(r["ncc"]) >= 0.90):
                continue
            a, b = r["a"], r["b"]
            if b[0] == RAW:
                a, b = b, a
            if a[0] != RAW:
                continue
            if b[0] == RAW:
                join(a[1], b[1])
            else:
                cross.add(a[1])
                hits[b[0]].add(a[1])
    linked = np.unique([group(i) for i in range(len(source))], return_inverse=True)[1]

    def keep(x):
        return ~np.isin(linked, [linked[i] for i in x])

    clean = keep(local | cross | known)
    summary = dict(
        files=len(files),
        videos=len(video),
        groups=int(linked.max() + 1),
        known_pretrain=len(known),
        whole_local=len(local),
        waveform=len(cross),
        by_source={k: len(v) for k, v in hits.items()},
        strict_files=int(clean.sum()),
        strict_groups=len(np.unique(linked[clean])),
        groups_digest=digest(linked.tolist()),
        strict_digest=digest(clean.tolist()),
    )
    return linked, clean, summary


if __name__ == "__main__":
    g, c, q = memberships()
    print(q, flush=True)
    PRIVATE.mkdir(exist_ok=True)
    np.savez(PRIVATE / "groups.npz", group=g, clean=c)
    create(RES / "groups72.json", q)
