import concurrent.futures
import subprocess
import sys
from pathlib import Path

# Pass a frozen profile directory to compile a standalone PCM reader as well.
profile = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
root = Path(__file__).resolve().parent.parent
m = Path("esp/managed_components/espressif__esp-tflite-micro").resolve()
srcs = [Path(__file__).resolve().with_name("micro.cc")]
micro = m / "tensorflow/lite/micro"
for p in [
    *micro.glob("*.cc"),
    *micro.glob("arena_allocator/*.cc"),
    *micro.glob("memory_planner/*.cc"),
    *micro.glob("kernels/internal/*.cc"),
]:
    if not any(x in p.name for x in ("test", "mock", "fake", "bench", "recording")):
        srcs.append(p)
for s in [
    "conv",
    "conv_common",
    "depthwise_conv",
    "depthwise_conv_common",
    "kernel_util",
    "concatenation",
    "pooling",
    "pooling_common",
]:
    srcs.append(micro / "kernels" / (s + ".cc"))


def compile_one(src):
    flags = []
    obj = "om/" + src.name + ".o"
    if profile and src == srcs[0]:
        flags = ["-DTINYDOG_PCM", "-I" + str(root / "esp32/main"), "-I" + str(profile)]
        obj = "om/" + profile.name + ".pcm.o"
    if (
        not flags
        and Path(obj).exists()
        and Path(obj).stat().st_mtime > src.stat().st_mtime
    ):
        return obj
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-ffunction-sections",
            "-fdata-sections",
            "-w",
            "-DTF_LITE_STATIC_MEMORY",
            *flags,
            "-I" + str(m),
            "-I" + str(m / "third_party/flatbuffers/include"),
            "-I" + str(m / "third_party/kissfft"),
            "-c",
            str(src),
            "-o",
            obj,
        ],
        check=True,
    )
    return obj


Path("om").mkdir(exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    objs = list(pool.map(compile_one, srcs))
subprocess.run(
    [
        "c++",
        *(["-Wl,-dead_strip"] if sys.platform == "darwin" else ["-Wl,--gc-sections"]),
        *objs,
        "-o",
        profile.name + "-pcm" if profile else "micro",
    ],
    check=True,
)
