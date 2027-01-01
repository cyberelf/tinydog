"""Convert and evaluate on development data, without opening the historical partitions."""

import json
import sys

from convert import convert
from infer90 import Network
from score90 import T, calibrate


def run(name):
    convert(name)
    net = Network(name)
    (T / (name + "_io.json")).write_text(json.dumps(net.config, indent=2))
    for part in ["valid", "cal"]:
        net.run(part)
    calibrate(name)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
