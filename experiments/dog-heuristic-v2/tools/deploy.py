"""Create a tidy firmware source distribution and recheck the exact object and scores."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from audio4 import ROOT, R, digest, dump, loadjson
from compile_gp import measure
from prepare6 import index, pcm
from runtime import library, stream
from score import PARTS, verify_selection

STYLE = "{BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 100, SortIncludes: Never}"


def main():
    verify_selection()
    out = ROOT / "esp32"
    out.mkdir(exist_ok=True)
    report = {}
    for tag in ("tiny", "micro", "four", "eight"):
        src = ROOT / "generated" / tag
        ref = loadjson(src / "esp32.json")
        with tempfile.TemporaryDirectory(prefix="c_") as tmp:
            p = Path(tmp)
            body = (src / "dog.c").read_text()
            for key in ("log8", "lagval"):
                if body.count(key + "(") == 1:
                    body, n = re.subn(
                        r"static inline int " + key + r"\([^\n]+?\{[^{}]*\}\n", "", body
                    )
                    assert n == 1
            (p / "dog.c").write_text(body)
            shutil.copyfile(src / "dog.h", p / "dog.h")
            fmt = shutil.which("clang-format")
            if fmt:
                subprocess.run(
                    [fmt, "-i", "-style=" + STYLE, "dog.c", "dog.h"], cwd=p, check=True
                )
            subprocess.run(
                [
                    "cc",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsyntax-only",
                    "dog.c",
                ],
                cwd=p,
                check=True,
            )
            result = measure(p)
            assert all(result[k] == ref[k] for k in result)
            assert digest(p / "dog.o") == ref["object_sha256"]
            lib = library(p, str(p / "deploy"))
            assert lib.state_bytes() == ref["state_bytes"]
            counts = {}
            for part in PARTS:
                scores, decisions = stream(lib, pcm(part), index(part))
                with np.load(R / (part + "_scores.npz")) as z:
                    assert np.array_equal(scores, z[tag])
                assert np.array_equal(
                    decisions,
                    scores
                    >= loadjson(ROOT / "selection.json")["programs"][tag]["threshold"],
                )
                counts[part] = len(scores)
            folder = out / tag
            folder.mkdir(exist_ok=True)
            for name in ("dog.c", "dog.h"):
                shutil.copyfile(p / name, folder / name)
            shutil.copyfile(src / "esp32.json", folder / "esp32.json")
            report[tag] = {
                "identical_object_sha256": ref["object_sha256"],
                "identical_scores": counts,
            }
            print(
                tag,
                result["bytes"],
                "bytes, identical code and",
                sum(counts.values()),
                "scores",
            )
    shutil.copyfile(ROOT / "src/INTEGRATE.md", out / "README.md")
    shutil.copyfile(ROOT / "src/portcheck.c", out / "portcheck.c")
    dump(R / "deployment.json", report)


if __name__ == "__main__":
    main()
