"""Describe short support, annotations and boundary errors on development data only."""

from collections import Counter

from fit12 import boundaries
from learn13 import RES, load, refs, truth
from learning import save
from targets import union


def describe(p, key):
    z = load(p, key)
    g, st = boundaries(p)
    y = truth(p)
    a = Counter()
    called = Counter()

    def shape(d):
        if d <= 0.05:
            return "<=0.05"
        if d <= 0.1:
            return "<=0.10"
        if d <= 0.25:
            return "<=0.25"
        if d <= 0.5:
            return "<=0.50"
        if d <= 1:
            return "<=1"
        return ">1"

    for i, row in enumerate(refs(p)):
        events = union(row["broad"])
        if not events:
            continue
        j = st[i]
        n = len(y[g == i])
        kind = (
            "pant"
            if row["pant"]
            else ("rough" if row["rough"] else ("bark" if row["bark"] else "other"))
        )
        called[kind] += n
        for r, e in enumerate(z[j : j + n] >= 0):
            t = 0.5 * r
            if y[j + r] == e:
                continue
            if e:
                gap = min(max(l - t - 1, t - h, 0.0) for l, h in events)
                a["fp " + shape(gap)] += 1
                called[kind + "_fp"] += 1
            else:
                duration = sum(max(0, min(t + 1, h) - max(l, t)) for l, h in events)
                a["fn " + shape(duration)] += 1
                called[kind + "_fn"] += 1
    return dict(bins=dict(sorted(a.items())), counts=dict(called))


if __name__ == "__main__":
    z = {p: describe(p, "st13_control") for p in ["cal", "animaldev"]}
    save(z, RES / "timing_error13.json")
    print(z)
