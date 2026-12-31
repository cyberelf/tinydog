"""Calculate V2 on the newly collected calibration set, never on the new test split at this stage."""

import numpy as np

from data import load
from inference import cached
from metrics import choose, desc, report
from v2_inference import config

if __name__ == "__main__":
    d = cached("cal", ["v2_context", "v2_single"])
    np.savez("cal_base.npz", **d)
    y = load("cal", "tags")[:, 0].max(1)
    for name, z in d.items():
        print(
            name,
            desc(choose(z, y)),
            report(z, y, config()[name.split("_")[1]]["thresholds"]["recall90"]),
            flush=True,
        )
