"""Make an optional test-only ESP-IDF build in the data scratch directory."""

import shutil
from pathlib import Path

import numpy as np
from audio_data import ROOT, read, sample


def rows():
    return [r for r in read("windows.csv") if r["split"] == "-1"]


def picks():
    d = rows()
    rng = np.random.default_rng(6242)
    picked = [
        int(rng.choice([j for j, r in enumerate(d) if r["breed"] == str(k)]))
        for k in range(5)
    ]
    for label in ["dog", "dog_noise", "background"]:
        picked.extend(
            rng.choice(
                [j for j, r in enumerate(d) if r["tag"] == label], 3, replace=False
            )
        )
    assert len(picked) == 14
    # Three clips from one dog, then four adjacent windows from one continuous recording.
    return picked + [0, 1, 2, 640, 641, 642, 643]


def generate(target):
    r = rows()
    ids = picks()
    audio = [np.rint(sample(r[i]) * 32768).astype("int16") for i in ids]

    def cpp(a):
        return "{" + ",".join(map(str, a)) + "}"

    (target / "main/replay.inc").write_text(
        "static const int16_t recordings[21][16000]={"
        + ",\n".join(cpp(a) for a in audio)
        + "};\n"
        + "static const int numbers[21]="
        + cpp(ids)
        + ";\n"
    )
    with (target / "main/CMakeLists.txt").open("a") as f:
        f.write("\ntarget_compile_definitions(${COMPONENT_LIB} PRIVATE DOG_REPLAY)\n")


if __name__ == "__main__":
    folder = Path("check-esp32")
    shutil.copytree(ROOT / "esp32", folder)
    generate(folder)
