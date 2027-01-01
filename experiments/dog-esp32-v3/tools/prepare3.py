"""Reuse the V2 training partitions, device frontend and teacher targets, without loading a pretrained backbone."""

from augment import augment
from prepare import DEV, TRAIN, prepare
from teacher import make

if __name__ == "__main__":
    for p in TRAIN + ("weak",) + DEV:
        prepare(p)
    for p in TRAIN:
        augment(p, 4000, encoder=lambda _: None)
    make(["strong", "room", "weak", "strong4000", "room4000"])
