"""Freeze the four configurations, then grade only after replaying the locked graphs."""

import argparse

from freeze90 import lock
from grade90 import make

NAMES = {
    "accuracy": "jointmap9",
    "compact": "narrowLocal",
    "voice": "localVoice",
    "home": "homeMap9",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "grade"))
    args = parser.parse_args()
    if args.action == "lock":
        lock(NAMES)
    else:
        make(NAMES)
