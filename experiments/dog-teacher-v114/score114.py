"""Join the frozen V11 output to reference labels. No fitting or threshold search."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cache11 import CACHE, index
from canine import DOG_HASH
from events19 import LABELS, TASKS, read
from pool71 import DOG, labels
from tables11 import dense_features, layout
from targets import wins

from fetch114 import pools
from infer114 import digest, inputs
from measures114 import CUTS, DRAWS, SEED, bursts, coverage, grouped


@dataclass
class Clip:
    group: str
    samples: int
    score: np.ndarray
    peak: np.ndarray
    events: dict


def load_raw(part):
    base = CACHE / part
    frozen = json.loads((base / "frozen114.json").read_text())
    if (
        frozen["weight"] != DOG_HASH
        or frozen["inputs"] != inputs(part)
        or frozen["prediction"] != digest(base / "canine.bin")
    ):
        raise ValueError("prediction or input changed")
    files = index(part)["files"]
    raw = np.fromfile(base / "canine.bin", dtype="<f2").astype("f")
    if raw.shape != (files[-1][3],) or not np.isfinite(raw).all():
        raise ValueError("frame alignment")
    z = dense_features(raw[:, None], files)[:, 0]
    ids = layout(files)[0]
    cuts = np.r_[0, np.bincount(ids).cumsum()]
    tracks = [
        (n, raw[a:b], z[cuts[i] : cuts[i + 1]]) for i, (_, n, a, b) in enumerate(files)
    ]
    return tracks, frozen


def truth(part):
    if part == "valid":
        records = json.loads((CACHE / part / "supervision.json").read_text())
        for row in records:
            yield row["source"], {"broad": row["broad"]}
    elif part == "animals":
        from animals114 import animal_tags, choose

        tags = animal_tags()

        for key, uid, dog, bark, _ in choose():
            yield uid, {"dog": dog, "bark": bark, "labels": tags[key]}
    elif part == "play":
        for _, dog, _, expert in read():
            table = {
                key: [(a, b) for a, b, t in expert if t in ids]
                for key, ids in TASKS.items()
                if key in ("broad", "vocal")
            }
            for i, name in enumerate(LABELS):
                table[name] = [(a, b) for a, b, t in expert if t == chr(65 + i)]
            yield str(dog), table
    else:
        p, q = labels()
        for k in pools()[part]:
            yield (
                k,
                {
                    key: [(a, b) for c, a, b in rows[k] if c == DOG]
                    for key, rows in (("poly", p), ("mono", q))
                },
            )


def join(part, tracks, skip):
    out = []
    for i, ((n, raw, peak), (group, refs)) in enumerate(
        zip(tracks, truth(part), strict=True)
    ):
        if i in skip:
            continue
        if part != "animals":
            for key, events in refs.items():
                if any(a < 0 or a >= b or a >= n / 16000 for a, b in events):
                    raise ValueError("invalid annotation")
                refs[key] = [(a, min(b, n / 16000)) for a, b in events]
        if len(raw) != (n + 639) // 640 or len(peak) != len(wins([], n)):
            raise ValueError("grid mismatch")
        out.append(Clip(group, n, raw, peak, refs))
    if len(out) != len(tracks) - len(skip):
        raise ValueError("excluded index")
    return out


def window_items(clips, field):
    return [(c.group, wins(c.events[field], c.samples), c.peak) for c in clips]


def clip_items(clips, field):
    return [
        (c.group, np.array([bool(c.events[field])]), np.array([c.score.max()]))
        for c in clips
    ]


def kind_hits(clips, field):
    """Measure how many reference intervals contain any detection. This is not event precision."""
    hits = defaultdict(int)
    for c in clips:
        times = c.events[field]
        hits["intervals"] += len(times)
        y = wins(times, c.samples)
        hits["windows"] += int(y.sum())
        for label, cut in CUTS.items():
            hits[label + "_intervals"] += int(coverage(times, c.score >= cut).sum())
            hits[label + "_windows"] += int((y & (c.peak >= cut)).sum())
    hits["groups"] = len({c.group for c in clips if c.events[field]})
    hits["recordings"] = sum(bool(c.events[field]) for c in clips)
    return dict(hits)


def background(clips):
    if any(c.events["poly"] or c.events["mono"] for c in clips):
        raise ValueError("unexpected positive control")
    hrs = sum(c.samples for c in clips) / 57600000
    out = {
        "files": len(clips),
        "hours": round(hrs, 6),
        "windows": sum(len(c.peak) for c in clips),
    }
    for label, cut in CUTS.items():
        alerts = [bursts(c.score >= cut) for c in clips]
        out[label] = {
            "files_hit": sum(t > 0 for t in alerts),
            "bursts": sum(alerts),
            "bursts_per_hour": round(sum(alerts) / hrs, 4),
            "windows": sum(int((c.peak >= cut).sum()) for c in clips),
        }
    return out


def field_lengths(clips):
    data = {
        key: defaultdict(int) for key in ("up_to_5", "5_to_10", "over_10", "poly_only")
    }
    for c in clips:
        spans = c.events["poly"]
        short, mid, total = [
            wins([(a, b) for a, b in spans if b - a <= d], c.samples)
            for d in (5, 10, np.inf)
        ]
        for key, mask in zip(
            data,
            [
                short,
                mid & ~short,
                total & ~mid,
                total & ~wins(c.events["mono"], c.samples),
            ],
            strict=True,
        ):
            data[key]["windows"] += int(mask.sum())
            for label, cut in CUTS.items():
                data[key][label] += int((mask & (c.peak >= cut)).sum())
    return data


def bark_errors(clips):
    out = {key: defaultdict(int) for key in CUTS}
    for c in clips:
        bark, vocal, broad = [
            wins(c.events[k], c.samples) for k in ("Bark/yelp", "vocal", "broad")
        ]
        if (bark & ~vocal).any() or (vocal & ~broad).any():
            raise ValueError("reference hierarchy")
        for label, cut in CUTS.items():
            fp = (c.peak >= cut) & ~bark
            out[label]["other_vocal"] += int((fp & vocal).sum())
            out[label]["pant_only"] += int((fp & broad & ~vocal).sum())
            out[label]["outside_broad"] += int((fp & ~broad).sum())
    return out


def animal_errors(rows):
    # A clip may carry more than one non-dog label.
    table = {}
    for category in (
        "Bird",
        "Cat",
        "Insect",
        "Livestock_and_farm_animals_and_working_animals",
    ):
        match = [
            decisions
            for c, decisions in rows
            if not c.events["dog"] and category in c.events["labels"]
        ]
        table[category] = dict(
            total=len(match),
            **{key: sum(bool(v[key]) for v in match) for key in rows[0][1]},
        )
    return table


def evaluate(parts):
    screen = (
        json.loads(Path("screen114.json").read_text())
        if parts
        else {"pairs": {}, "removed": {}}
    )
    if len(set(parts)) != len(parts) or set(parts) != set(screen["removed"]):
        raise ValueError("use the same partitions for screening and scoring")
    bank = {}
    checks = {}
    # Verify all frozen predictions before opening the target tables.
    for p in ["valid"] + list(parts):
        bank[p], checks[p] = load_raw(p)
    clips = {p: join(p, v, screen["removed"].get(p, [])) for p, v in bank.items()}
    units, groups = {}, {}
    stats = {
        "weight": DOG_HASH,
        "cuts": CUTS,
        "bootstrap": {"seed": SEED, "draws": DRAWS},
        "screening": {
            "pairs": screen["pairs"],
            "removed": {p: len(v) for p, v in screen["removed"].items()},
        },
        "corpora": {},
        "metrics": units,
    }
    for p, rows in clips.items():
        stats["corpora"][p] = {
            "files": len(rows),
            "samples": sum(c.samples for c in rows),
            "batch": checks[p]["batch"],
            "device": checks[p]["device"],
            "prediction": checks[p]["prediction"],
            "pcm": checks[p]["inputs"]["pcm.bin"],
        }

    def add(name, items):
        units[name], groups[name] = grouped(items)
        r = units[name]
        print(
            name,
            r["units"],
            r["positives"],
            [
                (
                    k,
                    r[k]["tp"],
                    r[k]["fp"],
                    r[k]["fn"],
                    r[k]["precision"],
                    r[k]["recall"],
                )
                for k in CUTS
            ],
            flush=True,
        )

    add("barkopedia_dev", window_items(clips["valid"], "broad"))
    for label, expected in zip(CUTS, [(836, 14, 72), (886, 26, 22)], strict=True):
        r = units["barkopedia_dev"][label]
        if (r["tp"], r["fp"], r["fn"]) != expected:
            raise ValueError("failed reproduction of V12 diagnostic")

    if "event" in clips:
        dog = clips["event"]
        add("field_positive_files", window_items(dog, "poly"))
        stats["field_lengths"] = field_lengths(dog)
        stats["field_interval_coverage"] = kind_hits(dog, "poly")
        if "background" in clips:
            all_field = dog + clips["background"]
            add("field_all", window_items(all_field, "poly"))
            add("field_mono", window_items(all_field, "mono"))
            add("field_recording", clip_items(all_field, "poly"))
            stats["background"] = background(clips["background"])
    if "play" in clips:
        play = clips["play"]
        add("play_broad", window_items(play, "broad"))
        add("play_without_pant", window_items(play, "vocal"))
        add("play_bark", window_items(play, "Bark/yelp"))
        stats["bark_false_positive_windows"] = bark_errors(play)
        stats["play_coverage"] = {k: kind_hits(play, k) for k in LABELS[:8]}
    if "animals" in clips:
        animals = clips["animals"]
        add("animals_recording", clip_items(animals, "dog"))
        stats["animals_negative_tags"] = animal_errors(
            [(c, {k: c.score.max() >= v for k, v in CUTS.items()}) for c in animals]
        )
        bark = [c for c in animals if c.events["bark"]]
        if any(not c.events["dog"] for c in bark):
            raise ValueError("taxonomy")
        stats["bark_clips"] = dict(
            total=len(bark),
            **{
                key: sum(bool(c.score.max() >= cut) for c in bark)
                for key, cut in CUTS.items()
            },
        )
    return stats, groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    args = ap.parse_args()
    result, tables = evaluate(args.parts)
    folder = Path("out114")
    folder.mkdir(exist_ok=True)
    (folder / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (folder / "groups.json").write_text(
        json.dumps(tables, separators=(",", ":")) + "\n"
    )
