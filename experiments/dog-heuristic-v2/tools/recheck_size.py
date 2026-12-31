"""Verify the size numbers from the packaged C sources without touching the originals."""

import shutil
import tempfile
from pathlib import Path

from audio4 import ROOT, digest, loadjson
from compile_gp import measure

with tempfile.TemporaryDirectory(prefix="dog_size.") as td:
    target = Path(td)
    for parent in ("generated", "esp32"):
        if not (ROOT / parent).is_dir():
            continue
        for src in sorted((ROOT / parent).iterdir()):
            if not (src / "esp32.json").is_file():
                continue
            for name in ("dog.c", "dog.h"):
                shutil.copyfile(src / name, target / name)
            result = measure(target)
            old = loadjson(src / "esp32.json")
            assert all(result[k] == old[k] for k in result), (src, result, old)
            print(
                parent,
                src.name,
                result["bytes"],
                "bytes",
                "object identical"
                if digest(target / "dog.o") == old["object_sha256"]
                else "section sizes identical",
            )
