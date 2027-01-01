"""Train on an additional 250 ms offset without changing the deployment stride."""

from augment import augment
from prepare import TRAIN
from stream_features import extract


def encode(p):
    extract(p, taps=(7, 9, 10), maps=(7, 9))


if __name__ == "__main__":
    for part in TRAIN:
        augment(part, 4000, encoder=encode)
