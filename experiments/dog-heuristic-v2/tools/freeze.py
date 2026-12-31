"""Export and verify complete deployments before historical evaluation."""

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from checks import probes, utc
from compile_gp import FLAGS, PREFIX, command, measure
from emit import render
from fit import halves
from prepare6 import index, pcm
from runtime import library, probe_idx, stream
from select_gp import BUDGET
from trial import assess
from windows import evaluate


def validate(tag, folder, program):
    cfg = program["cfg"]
    lib = library(folder, "check_" + tag)
    assert lib.state_bytes() == program["state"]
    scores = []
    for key in ("valid", "cal", "probe"):
        f, r = halves(key, cfg.get("spec", False))
        z = evaluate(f, r, cfg)
        x = pcm(key) if key != "probe" else probes().reshape(-1, 8000)
        idx = index(key) if key != "probe" else probe_idx()
        y, b = stream(lib, x, idx)
        assert np.array_equal(z, y), (tag, key, np.flatnonzero(z != y)[:12])
        assert np.array_equal(b, z >= program["threshold"])
        scores.append(z)
    review = assess(*scores)
    for key, v in review.items():
        assert program[key] == v, (tag, key)
    assert review["passed"]
    return scores[1]


def main():
    dest = ROOT / "selection.json"
    assert not dest.exists() and not (R / "predictions.json").exists()
    programs = loadjson("picked.json")
    cal = {}
    for tag, entry in programs.items():
        folder = ROOT / "generated" / tag
        state = render(
            folder,
            entry["cfg"],
            entry["threshold"],
            entry["home_threshold"],
            entry["inline"],
        )
        size = measure(folder)
        assert size["bytes"] == entry["bytes"] and state == entry["state"]
        assert size["bytes"] <= BUDGET[tag.removeprefix("fixed_")]
        cal[tag] = validate(tag, folder, entry)
        dump(
            folder / "esp32.json",
            dict(
                size,
                state_bytes=state,
                input_bytes=640,
                object_sha256=digest(folder / "dog.o"),
            ),
        )
        (folder / "dog.o").unlink()
        (folder / "dog.su").unlink()
        entry["sha256"] = {p.name: digest(p) for p in sorted(folder.iterdir())}
        print(
            "verified",
            tag,
            entry["bytes"],
            entry["state"],
            entry["threshold"],
            entry["home_threshold"],
            flush=True,
        )
    from trial import labels

    np.savez_compressed(R / "calibration.npz", truth=labels()[1], **cal)
    files = (
        ["protocol.json"]
        + [
            "results/" + n
            for n in [
                "audit.json",
                "features.json",
                "spectrum_features.json",
                "peak_features.json",
                "tiny_search.json",
                "readouts.json",
                "calibration.npz",
            ]
        ]
        + [
            "results/" + p + n + ".json"
            for p in ["", "spectrum_", "peak_"]
            for n in ["evolution", "search_counts"]
        ]
    )
    selector = {
        "frozen_utc": utc(),
        "primary": "micro",
        "programs": programs,
        "sha256": {n: digest(ROOT / n) for n in files},
        "toolchain": command([PREFIX + "gcc", "--version"], ROOT).splitlines()[0],
        "flags": ["-mdynconfig=.../xtensa_esp32.so", *FLAGS[1:]],
    }
    dump(dest, selector, True)


if __name__ == "__main__":
    main()
