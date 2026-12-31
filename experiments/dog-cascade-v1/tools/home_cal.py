"""Standalone secondary threshold calibration split from DCASE training, no evaluation audio."""

import prep
from audio4 import sig
from prepare6 import pack


def build():
    # Reuse the source manifest. No overlap with search sources or scored household videos.
    targets = {a["path"]: a for a in prep.rows("partitions.csv") if a["split"] == "cal"}
    prep.MEMORY["cal"] = None
    out = prep.Store("cal")
    for name, w in prep.home("real"):
        if name in targets:
            entry = targets.pop(name)
            assert sig(w) == entry["sha256"]
            out.add(name, entry["video"], w)
    assert not targets
    out.finish()
    pack("cal")


if __name__ == "__main__":
    build()
