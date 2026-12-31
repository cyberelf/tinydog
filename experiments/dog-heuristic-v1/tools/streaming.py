"""Repackage the identical 1s decisions to consume 20 ms of PCM at a time."""

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from export6 import api, measure
from freeze import library, stream
from prepare6 import index, pcm
from score import PARTS, verify_selection


def render_feed(tag, rule, folder):
    src = ROOT / "generated" / tag
    c = (src / "dog.c").read_text()
    if tag == "peak":
        assert 240 * sum(abs(x) for x in rule["gene"][:8]) < 32768
        fields = "    int16_t last,peak;\n    uint8_t count;"
        c = c[: c.index("/* A 20 ms")]
    else:
        assert tag == "micro" and rule["bank"] == "micro"
        fields = "    uint16_t sum[32];\n    uint8_t lo[32],hi[32],pos,block,ready;"
        # Overlap input and previous sample for a branch-free sign change count.
        c = c.replace("int z=0,mx=0,e=0;", "int z=0,mx=0,e=0,prev=p[0];")
        c = c.replace(
            "if(i && (p[i]^p[i-1])<0)z++;",
            "z+=((uint16_t)(p[i]^prev))>>15;\n        prev=p[i];",
        )
        c = (
            c[: c.index("static void half_frames")]
            + c[c.index("#ifndef BARK_PROGRAM") : c.index("void dog_reset")]
        )
    h = api(rule["threshold"], fields)
    h = (
        h.replace("500 ms blocks", "20 ms blocks")
        .replace("dog_push", "dog_feed")
        .replace("8000", "320")
    )
    h = h.replace(
        "First call returns -1 (warm-up).\n   Subsequent calls return 0 or 1.",
        "Returns -1 until a window is ready.\n   Returns 0 or 1 after 50 blocks, then every 25 blocks.",
    )
    h = h.replace(
        "typedef struct {",
        f"#define DOG_HOME_THRESHOLD ({rule['home_threshold']})\ntypedef struct {{",
    )
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "dog.h").write_text(h)
    (folder / "dog.c").write_text(c + (ROOT / "src" / (tag + "_feed.c")).read_text())


def main():
    model = verify_selection()["programs"]
    for tag in ("peak", "micro"):
        folder = ROOT / "stream" / tag
        render_feed(tag, model[tag], folder)
        m = measure(folder)
        lib = library(folder, "feed_" + tag, True)
        m.update(
            state_bytes=lib.state_bytes(),
            input_bytes=640,
            object_sha256=digest(folder / "dog.o"),
        )
        (folder / "dog.o").unlink()
        (folder / "dog.su").unlink()
        checked = {}
        for part in PARTS:
            path = R / (part + "_scores.npz")
            assert (
                digest(path)
                == loadjson(R / "predictions.json")["parts"][part]["sha256"]
            )
            s, p = stream(lib, pcm(part), index(part))
            assert np.array_equal(s, np.load(path)[tag])
            assert np.array_equal(p, s >= model[tag]["threshold"])
            checked[part] = len(p)
        m["identical_windows"] = checked
        print(tag, m, flush=True)
        dump(folder / "esp32.json", m)


if __name__ == "__main__":
    main()
