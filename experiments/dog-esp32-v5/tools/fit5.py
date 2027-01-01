"""Rebuild candidate features and fit the prescribed training matrix in a fresh directory."""

import subprocess
import sys
from pathlib import Path

from encode5 import T, extract
from export5 import export
from release5 import screen
from summary5 import SOURCES


def main():
    from augment import augment
    from prepare import prepare

    if (T / "development.json").exists() or (T / "frozen.json").exists():
        raise FileExistsError("Use a fresh T for development")
    for p in ("valid", "cal", "strong", "room", "weak"):
        prepare(p)
    for p in ("room", "strong"):
        augment(p, 4000, lambda _: None)
    scripts = Path(__file__).resolve().parent
    subprocess.run([sys.executable, scripts / "graphs5.py"], check=True)
    for source, names in SOURCES.items():
        encoder = {"trunk": "v1-accuracy", "layer11": "deeper"}.get(source, source)
        parts = ["cal", "room", "room4000", "weak"]
        if source != "v2-home":
            parts += ["valid", "strong", "strong4000"]
        for p in parts:
            extract(encoder, p)
        subprocess.run(
            [sys.executable, scripts / "train5.py", source, *names.split()], check=True
        )
        for recipe in names.split():
            export(f"{source}_{recipe}")
    screen()


if __name__ == "__main__":
    main()
