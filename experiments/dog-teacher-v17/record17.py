"""Save anonymous decisions for the reweighting and joint training ablations."""

from pathlib import Path
from record16 import Record

if __name__ == "__main__":
    out = Record(Path(__file__).resolve().parent)
    for k in ["joint17_1703", "voice17_1703"]:
        out.voice(k, "splitvalid17", [], [k])
    for k in ["jointcal17", "splithome17", "focusall17"]:
        out.home(k, "timing")
    out.finish()
