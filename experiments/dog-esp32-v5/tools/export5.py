"""Screen quantized candidates, then re-infer and calibrate finalists on development only."""

import json
import sys

import numpy as np
from encode5 import P, T, trunk
from graphs5 import base, info, project
from score90 import counts, final, input_features, load, params
from score_ba import best_cut

DEV = ("valid", "cal")


def export(run):
    cfg = load(run)
    name = "ba_" + run
    weights = dict(np.load(T / (run + ".npz")))
    source = cfg["source"]
    if source in ("trunk", "layer11"):
        model = project(base(source == "layer11"), weights)
        extra = {"tap": 10 + int(source == "layer11")}
    else:
        model = trunk(source).read_bytes()
        ex = load_v2(source)
        if source == "v4-joint":
            extra = {
                k: ex[k]
                for k in (
                    "planes",
                    "widths",
                    "cache_bytes",
                    "persistent_kib",
                    "work_kib",
                )
            }
            extra["widths"][-1] = cfg["width"]
        else:
            extra = {k: ex[k] for k in ("tap", "cache_bytes")}
            extra.update(
                {
                    "persistent_kib": 28 if ex["tap"] == 70 else 44,
                    "work_kib": 80 if ex["tap"] == 70 else 84,
                }
            )
    q = info(model)
    if "project.weight" not in weights:
        weights["read.weight"] = weights["read.weight"] / (24 * q["output"][0])
    for k in ("head.weight", "head.bias"):
        weights[k] = weights[k][:7].copy()
    # Auxiliary domain classification is used only as supervision.
    np.savez(T / f"{name}.npz", **weights)
    (T / f"{name}.tflite").write_bytes(model)
    (T / f"{name}_io.json").write_text(json.dumps(q, indent=2))
    cfg.update({**extra, "hidden": 32 if source == "v4-joint" else 64, "future": 0})
    (T / f"{name}.json").write_text(json.dumps(cfg, indent=2))
    return name


def load_v2(source):
    v, key = source.split("-")
    ref = json.loads(
        (P / "experiments" / f"dog-esp32-{v}" / "results/frozen.json").read_text()
    )["models"][key]
    return json.loads(
        (P.parent / f"dog-esp32-{v}" / "models" / (ref["name"] + ".json")).read_text()
    )


def project_only(name, part):
    from ai_edge_litert import schema_py_generated as schema

    cfg = load(name)
    raw = np.load(T / f"{cfg['source']}_{part}.npy")
    if raw.shape[-1] <= 64:
        return raw
    m = schema.ModelT.InitFromPackedBuf((T / f"{name}.tflite").read_bytes())
    _a, w, b = [m.subgraphs[0].tensors[i] for i in m.subgraphs[0].operators[-1].inputs]
    k = m.buffers[w.buffer].data.view("i1").reshape(64, 512)
    off = m.buffers[b.buffer].data.view("<i4")
    out = (raw.astype("f") + 128) @ k.astype("f").T + off
    return (
        np.rint(out * (b.quantization.scale / load(name + "_io")["output"][0])).clip(
            0, 255
        )
        - 128
    ).astype("i1")


def calibrate(name, exact):
    cfg = load(name)
    par = params(name)
    pairs = []
    parts = DEV if cfg["room"] > 0 else (("cal",) if cfg["room"] == 0 else ("valid",))
    for p in parts:
        d = np.load(T / f"{p}_labels.npz")
        if exact:
            f = np.load(T / f"{name}_{p}_emb.npz")
            assert f["sha"].item() == load(name + "_io")["sha256"]
            h = f["emb"]
        else:
            h = project_only(name, p)
        v = final(input_features(h, d["ids"], cfg["past"]), par)
        pairs.append((v, d["y"][:, 0].astype(bool)))
    cut, metric = best_cut(pairs)
    stats = {}
    for p, (v, y) in zip(parts, pairs, strict=True):
        stats[p] = counts(y, v >= cut)
    ba = [0.5 * (s["recall"] + s["tn"] / (s["tn"] + s["fp"])) for s in stats.values()]
    # All three device flags use the identical operating point.
    choice = {
        "common": cut,
        "cuts": {p: cut for p in DEV},
        "metrics": {p: {"common": s, "preset": s} for p, s in stats.items()},
        "mean_ba": metric,
    }
    if exact:
        (T / (name + "_choice.json")).write_text(json.dumps(choice, indent=2))
    print(name, *[round(x * 100, 3) for x in [metric, *ba]], flush=True)
    return choice


if __name__ == "__main__":
    for run in sys.argv[1:]:
        if run.startswith("ba_"):
            calibrate(run, True)
        else:
            calibrate(export(run), False)
