#!/usr/bin/env bash
# Refit V4 heads and rescore from the original manifests and bundled frozen weights.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd -P)"
out="${1:?supply an unused absolute output directory}"
if [[ "$out" != /* || -e "$out" || -L "$out" ]]; then
    echo "Choose an absolute output directory that does not already exist." >&2
    exit 2
fi
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
work="$(mktemp -d "$base/dog-teacher-retrain.XXXXXXXX")"
cleanup() {
    if [[ "$work" == "$base"/dog-teacher-retrain.???????? && -d "$work" ]]; then
        cd "$src"
        rm -rf -- "$work"
    fi
}
trap cleanup EXIT
export TMPDIR="$work/" TMP="$work" TEMP="$work" XDG_CACHE_HOME="$work/cache"
export PYTHONPYCACHEPREFIX="$work/pycache" TORCH_HOME="$work/torch" PIP_CACHE_DIR="$work/pip"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export CLANG_MODULE_CACHE_PATH="$work/clang" HF_HOME="$work/hf"
cd "$work"
root="$work/run"
mkdir -p "$root/models" "$root/results"
cp "$src"/*.py "$src/protocol.json" "$src/requirements.txt" "$src/reproduce.sh" "$root/"
cp -R "$src/encoder" "$src/prior" "$root/"
for f in sources.csv windows.csv partitions.csv extra_sources.json; do
    cp "$src/results/$f" "$root/results/"
done
device="${DEVICE:-mps}"
python "$root/fetch.py"
python "$root/newdata.py" meta real fresh cat
python "$root/prep.py" train valid real augment test fresh
python "$root/targets.py"
python "$root/extract.py" valid train room gain mix cats extra --device "$device"
python "$root/train4.py" atst
python "$root/train4.py" passt plain multi
python "$root/train4.py" passt target bark home
python "$root/jitter.py" atst passt
python "$root/joint.py"
python "$root/choose4.py" --lock
python "$root/score4.py" --device "$device"
python "$root/evaluate.py"
python "$root/errors4.py"
python "$root/check_signal.py"
python "$root/evaluate.py" --check
mkdir "$out"
cp -R "$root/." "$out/"
echo "Saved the new run to $out"
