"""Desktop INT8 inference and metric rules shared with the benchmark."""

import argparse
import json

import numpy as np
import soundfile as sf
from audio_data import CLASSES, ROOT, center, feat, transform
from scipy.signal import resample_poly


def lite(buf, x):
    import tensorflow as tf

    engine = tf.lite.Interpreter(
        model_content=buf,
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    engine.allocate_tensors()
    inp = engine.get_input_details()[0]
    out = engine.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]
    q = np.clip(np.rint(x / si) + zi, -128, 127).astype("int8")
    z = []
    for a in q:
        engine.set_tensor(inp["index"], a[None, ..., None])
        engine.invoke()
        z.append(engine.get_tensor(out["index"]).ravel())
    return (np.array(z, dtype="f") - zo) * so


def predict(spec, x, include="all"):
    scores = {}
    for k, item in spec["models"].items():
        if include != "all" and (item["kind"] == "breed") != (include == "breed"):
            continue
        features = transform(x, item["mode"])
        buf = (ROOT / "models" / (k + ".tflite")).read_bytes()
        scores[k] = lite(buf, features)
    return scores


def combine(spec, scores):
    z = 0.0
    s = 0.0
    for k, a in scores.items():
        m = spec["models"][k]
        if m["kind"] == "breed":
            z = z + a * m["weight"]
        else:
            s = s + (a.max(1) * 0.75 + a.mean(1) * 0.25) * m["weight"]
    return s, z


def recording(path):
    a, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(a):
        raise ValueError("Empty audio")
    a = a.mean(1)
    if rate != 16000:
        a = resample_poly(a, 16000, rate)
    return center(a) if len(a) < 16000 else a


def windows(a):
    # Same 49 frames and 12/13-frame alternating step as the streaming device.
    if len(a) < 15872:
        a = center(a)
    start = [
        p + j
        for p in range(0, len(a) - 15871, 8000)
        for j in (0, 3840)
        if p + j + 15872 <= len(a)
    ]
    aug = np.pad(a, (0, 128))
    return np.array(start), np.stack([aug[i : i + 16000] for i in start])


def trios(t, scores, cut):
    accepted = []
    for i, k in enumerate(t):
        if scores[i] < cut:
            continue
        if accepted and k - t[accepted[0]] > 240000:
            accepted.clear()
        if accepted and k - t[accepted[-1]] < 16000:
            continue
        accepted.append(i)
        if len(accepted) == 3:
            yield accepted
            accepted = []


def top(z):
    a, b = np.argsort(-z, kind="stable")[:2]
    return CLASSES[a] + " / " + CLASSES[b]


def main():
    from temporal import PROFILES, delayed

    parser = argparse.ArgumentParser(
        description="INT8 dog sound and five-breed inference"
    )
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--profile", choices=PROFILES, default="accuracy")
    parser.add_argument(
        "--trio",
        action="store_true",
        help="three separate clips of one dog, one highest-energy second each",
    )
    args = parser.parse_args()
    spec = json.loads((ROOT / PROFILES[args.profile]).read_text())
    if args.trio:
        if len(args.audio) != 3:
            parser.error("--trio requires exactly three input files")
        x = feat(np.stack([center(recording(p)) for p in args.audio]))
        score, z = combine(spec, predict(spec, x))
        for p, s, v in zip(args.audio, score, z, strict=True):
            print(p, f"score={s:.3f}", top(v) if s >= spec["threshold"] else "none")
        print(
            "trio",
            top(z.sum(0))
            if np.all(score >= spec["threshold"])
            else "need three detections",
        )
        return
    config = json.loads((ROOT / "results/temporal.json").read_text())[args.profile][
        "selected"
    ]
    alert = json.loads((ROOT / "results/alerts.json").read_text())[args.profile]
    detector = next(k for k, v in spec["models"].items() if v["kind"] == "frame")
    for path in args.audio:
        print(path)
        t, raw = windows(recording(path))
        outputs = [predict(spec, feat(raw[j : j + 64])) for j in range(0, len(t), 64)]
        scores = {k: np.concatenate([a[k] for a in outputs]) for k in outputs[0]}
        s, z = combine(spec, scores)
        lag = delayed(scores[detector][::2], np.zeros(len(t[::2])), config["alpha"])
        groups = {g[-1]: g for g in trios(t, s, spec["threshold"])}
        run = 0
        for i, start in enumerate(t):
            print(
                f"{start / 16000:.3f}s  score={s[i]:.3f}",
                top(z[i]) if s[i] >= spec["threshold"] else "none",
            )
            run = run + 1 if s[i] >= alert["threshold"] else 0
            if run == alert["n"]:
                print("alert dog=1")
            if i >= 2 and i % 2 == 0:
                q = lag[i // 2 - 1]
                print(f"lag500 score={q:.5f} dog={int(q >= config['threshold'])}")
            if i in groups:
                print("trio", top(z[groups[i]].sum(0)))


if __name__ == "__main__":
    main()
