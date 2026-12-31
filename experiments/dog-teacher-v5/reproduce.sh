#!/usr/bin/env bash
# Run in a Python 3.11 environment with requirements.txt already installed.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd -P)"
out="${1:?supply a new absolute output directory}"
if [[ "$out" != /* || -e "$out" || -L "$out" ]]; then
    echo "Choose a new absolute output directory." >&2
    exit 2
fi
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
work="$(mktemp -d "$base/dog-teacher-v5-replay.XXXXXXXX")"
cleanup() {
    if [[ "$work" == "$base"/dog-teacher-v5-replay.???????? && -d "$work" ]]; then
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
cp -R "$src/encoder" "$root/"
for f in sources.csv windows.csv partitions.csv extra_sources.json prior.json prior_{valid,test,fresh}.npz; do
    cp "$src/results/$f" "$root/results/"
done
device="${DEVICE:-mps}"
python "$root/test5.py"
python "$root/fetch.py"
python "$root/newdata.py" meta real fresh cat
python "$root/prep.py" train valid test fresh
python "$root/front5.py" valid train --device "$device"
for enc in atst passt; do
    python "$root/learn5.py" "$enc" clean --epochs 6 --steps 85 --device "$device"
done
python "$root/mixed5.py" --device "$device"
python "$root/targets.py"
python "$root/joint5.py"
python "$root/choose5.py"
python "$root/score5.py" --device "$device"
python "$root/evaluate.py"
python "$root/check_signal.py"
python "$root/evaluate.py" --check
mkdir "$out"
cp -R "$root/." "$out/"
echo "Saved the new run to $out"
