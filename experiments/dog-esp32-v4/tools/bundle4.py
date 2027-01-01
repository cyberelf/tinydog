"""Package the V4 controls using the verified V3 device runner."""

import sys
from pathlib import Path

from bundle3 import bundle
from compare4 import paired

if __name__ == "__main__":
    bundle(
        Path(sys.argv[1]).resolve(),
        version="V4",
        comparison=paired,
        extra_results=("mining.json", "mixtures.json", "repeat.json"),
    )
