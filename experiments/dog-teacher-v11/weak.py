"""Retrieve a pinned set of weakly-labelled training recordings."""

from newdata import DC, FILES
from parallel_data import run

FILES["weak"] = (
    DC + "weak_16k.tar.gz",
    364981720,
    "ab3ec4f18fc28b1106b0f79075ffe88a88e4d7e345f287412766c50aad01030d",
)
if __name__ == "__main__":
    run("weak")
