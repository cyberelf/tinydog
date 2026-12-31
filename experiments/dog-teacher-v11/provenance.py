"""Count source-video overlaps without exposing media IDs, samples or annotations."""

import gzip
import json
from pathlib import Path

from cache11 import index


def metadata(folder, source, key):
    for p in sorted((folder / source).glob("*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                yield json.loads(line)[key]


def count(folder):
    videos = {k.split("+")[1] for k in metadata(folder, "videos", "video")}
    regions = set(metadata(folder, "segments", "source"))
    segvideos = {v.split("+")[1] for v in regions}
    out = {
        "videos": len(videos),
        "segmented_videos": len(segvideos),
        "regions": len(regions),
    }
    for part in ["strong", "valid", "test", "room", "extra", "weak", "cal", "fresh"]:
        ids = [Path(r[0]).stem for r in index(part)["files"]]
        bark = part in ("strong", "valid", "test")
        vid = [s.split("+")[1] if bark else s[1:12] for s in ids]
        obs = dict(
            files=len(ids),
            videos=len(set(vid)),
            in_video_index=sum(v in videos for v in vid),
            in_segment_index=sum(v in segvideos for v in vid),
        )
        if bark:
            obs["same_region_id"] = sum(s[: s.rindex("+") + 6] in regions for s in ids)
        out[part] = obs
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(count(Path(sys.argv[1])), indent=2))
