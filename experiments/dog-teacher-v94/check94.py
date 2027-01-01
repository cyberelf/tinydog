"""Check the effect of every suppression rule using released aggregates."""

import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/("v91" if (ROOT.parent/"v91").exists() else "dog-teacher-v91")))
from verify91 import load,rows,SIZES


def check():
    total=0
    for k in ("fast","medium","full"):
        data=load(ROOT/"results"/(k+"94.json"))
        if set(data)!=set(SIZES):
            raise ValueError("coverage")
        for p,r in data.items():
            a=r["anchor"]
            total+=rows(p,r)
            if len(r)!=(11 if p=="valid" else 17):
                raise ValueError("rules")
            for name,u in r.items():
                if not 0<=u["affected"]<=u["changed"] or u["empty_fp"]>a["empty_fp"]:
                    raise ValueError("scope")
                for point in ["files","windows"]:
                    if point not in a:
                        continue
                    b=a[point]
                    z=u[point]
                    if z["tp"]>b["tp"] or z["fp"]>b["fp"] or z["fn"]<b["fn"]:
                        raise ValueError("not suppression only")
                    if point=="windows" and b["tp"]+b["fp"]-z["tp"]-z["fp"]!=u["changed"]:
                        raise ValueError("changed count")
    print("V94 verified",total,"suppression comparisons")


if __name__=="__main__":
    check()
