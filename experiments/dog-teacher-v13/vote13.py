"""Rank uncalibrated vocal detectors by channel-grouped validation.
Comparison includes the previous deployment, never thresholded historical labels.
"""

import argparse

from combine11 import calibrate
from learn13 import RES
from learning import save
from select12 import BASELINE, LEAN, compact, rate

GROUPS = {
    "more": ["b13_ref", "b13_mixed", "b13_eat", "b12_cut_both"],
    "devoice": ["b13_res", "b13_paired", "b13_station"],
    "negatives": ["b13_confuser", "b13_omit"],
    "adapt": ["a13_atst"],
    "aves": ["b13_aves", "b13_fauna"],
}


def unique(names):
    return list(dict.fromkeys(names))


def compare(name, add, extras=()):
    groups = {k: GROUPS[k] for k in add}
    if extras:
        groups["additional"] = list(extras)
    whole = sum(groups.values(), [])
    choices = {
        "deployed": LEAN,
        "v12": BASELINE,
        "mixed": unique(LEAN + whole),
        "all": unique(BASELINE + whole),
    }
    for k, values in groups.items():
        choices["plus_" + k] = unique(LEAN + values)
    for k, v in list(choices.items()):
        if k == "deployed":
            continue
        if k in ["mixed", "plus_additional", "plus_adapt"]:
            choices[k + "_compact"] = unique(
                [i for i in v if i not in ["b12_edge", "t12_cp"]]
            )
    summaries = {}
    for k, values in choices.items():
        r, _ = calibrate("valid", k, values, keep=False)
        summaries[k] = dict(value=rate(r), estimate=r, rule=compact(r))
    order = sorted(summaries, key=lambda k: -summaries[k]["value"])
    best = summaries[order[0]]["value"]
    eligible = [k for k in order if summaries[k]["value"] >= best - 0.00055]
    primary = min(eligible, key=lambda k: len(summaries[k]["rule"]["members"]))
    print("primary", primary, summaries[primary]["estimate"]["oof"])
    save(
        dict(
            primary=primary,
            order=order,
            options=summaries,
            criteria="5-fold channel split x 3. Tie tolerance 0.00055.",
        ),
        RES / (name + ".json"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("groups", nargs="+", choices=GROUPS)
    ap.add_argument("--extra", nargs="+", default=[])
    a = ap.parse_args()
    compare(a.name, a.groups, a.extra)
