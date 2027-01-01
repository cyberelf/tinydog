"""Offline cross-check of aggregate source and duplicate counts."""

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((RES / f"{name}90.json").read_text())


def check():
    a = read("selection")
    b = read("audio")
    c = read("audit")
    d = read("directory")
    if (
        d["count"] != 40966
        or d["digest"]
        != "1921c4de8ef193773ed9c97a66af7798846c42e14b333d2c65b055fb2c6bc664"
    ):
        raise ValueError("directory")
    if not (
        sum(a["licenses"].values())
        == sum(a["classes"].values())
        == a["total"]
        == b["files"]
        == b["archive_verified"]
        == c["original"]
        == 1512
    ):
        raise ValueError("counts")
    if (
        b["rates"] != [44100]
        or b["over_30_seconds"] != 2
        or abs(b["duration"] - 11772.48395) > 1.0e-4
    ):
        raise ValueError("audio")
    if len(c["compared"]) != 20 or c["compared"] != read("cross")["left"]:
        raise ValueError("coverage")
    for name in ("cross", "within"):
        row = read(name)
        summary = read("support_" + name)[0]
        if (
            row["pairs"] != summary["total_pairs"]
            or sum(o["possible"] for o in row["overlaps"]) != row["pairs"]
        ):
            raise ValueError("pairs")
        if summary["above_90_files"] != c["counts"][name + "90"]:
            raise ValueError("overlap count")
    if not (
        sum(c["counts"].values()) == c["excluded"] == a["total"] - c["retained"] == 34
    ):
        raise ValueError("mask")
    if sum(c["classes"].values()) != 1478 or any(
        n > a["classes"][k] for k, n in c["classes"].items()
    ):
        raise ValueError("classes")
    if (
        c["dog"] != 373
        or c["dog_uploaders"] != 135
        or c["classes"]["cat"] != 198
        or c["uploaders"] != 547
    ):
        raise ValueError("mix")
    print("V90 source totals and overlap counts verified")


if __name__ == "__main__":
    check()
