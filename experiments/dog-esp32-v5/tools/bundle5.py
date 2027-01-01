"""Build the local deployment package. Never publish the private scores or weights."""

import sys
from pathlib import Path

from bundle3 import bundle
from paired5 import compare, export
from summary5 import summarize


def paired(directory):
    export(directory)
    (directory / "summary.csv").write_text(summarize(directory))
    return compare(directory)


if __name__ == "__main__":
    bundle(
        Path(sys.argv[1]).resolve(),
        version="V5",
        comparison=paired,
        extra_results=("baseline.csv", "summary.csv"),
    )
