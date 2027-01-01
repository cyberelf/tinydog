"""Validate numerical parity reports without importing model packages."""

from pathlib import Path
import json
import math

from prompts93 import PROMPTS,FAMILY,LABELS

RES=Path(__file__).resolve().parent/"results"


def verify():
    ref=json.loads((RES/"ref93.json").read_text())
    tests=json.loads((RES/"proof93.json").read_text())
    if len(set(PROMPTS))!=ref["queries"] or len(PROMPTS)!=94 or len(LABELS)!=20:
        raise ValueError("text queries")
    if len(FAMILY)!=len(PROMPTS) or set(FAMILY)!=set(range(len(LABELS))):
        raise ValueError("groups")
    if tests["checkpoint"]!="779eb2e645bc986a3899d7b6195cd12b42ce57c0eb27b87494e336df746438db":
        raise ValueError("asset")
    if [r["length"] for r in ref["signals"]]!=[6387,18093,76133,160000]:
        raise ValueError("scope")
    for mode,bounds in [("full",[.001,.005,.05]),("mixed",[.015,.035,.25])]:
        if tests["thresholds"][mode]!=bounds:
            raise ValueError("bound")
        for d,r in zip(tests[mode],ref["signals"],strict=True):
            if d["length"]!=r["length"] or r["frames"]!=(r["length"]+639)//640 or not (0<=r["direct_max"]<.002):
                raise ValueError("duration")
            v=d["relative"]
            if set(v)!={"7","14","21","28","output"} or any(not math.isfinite(x) or x<0 for x in v.values()):
                raise ValueError("layers")
            actual=[max(v.values()),d["mean_logit"],d["max_logit"]]
            if not d["passed"] or not all(0<=x<y for x,y in zip(actual,bounds,strict=True)):
                raise ValueError("tolerance")
    if tests["selected"]!="mixed":
        raise ValueError("backend")
    print("V93 verified 94 queries and 8 numerical comparisons")


if __name__=="__main__":
    verify()
