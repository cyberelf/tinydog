from pathlib import Path

from uncertainty19 import run

if __name__ == "__main__":
    run(
        Path(__file__).resolve().parent,
        [
            ("valid", "base", "speech_conditional_soft_confirmed"),
            (
                "valid",
                "baseline_conditional_soft_confirmed",
                "speech_conditional_soft_confirmed",
            ),
        ],
        "intervals20",
    )
