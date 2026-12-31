from pathlib import Path

from uncertainty19 import run

if __name__ == "__main__":
    run(
        Path(__file__).resolve().parent,
        [
            ("valid", "b21_full2_single", "b21_full1_single"),
            ("cal", "w21_full2_single", "w21_full1_single"),
            ("valid", "base", "b21_full1_metric"),
            ("cal", "base", "w21_full1"),
        ],
        "intervals21",
    )
