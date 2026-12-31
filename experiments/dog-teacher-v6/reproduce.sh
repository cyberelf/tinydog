#!/usr/bin/env bash
# Refit V6 from the bundled frozen V4/V5 and public event detector weights.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd -P)"
out="${1:?supply a new absolute output directory}"
if [[ "$out" != /* || -e "$out" || -L "$out" ]]; then
    echo "Choose a new absolute output directory." >&2
    exit 2
fi
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
work="$(mktemp -d "$base/dog-v6-replay.XXXXXXXX")"
cleanup() {
  if [[ "$work" == "$base"/dog-v6-replay.???????? && -d "$work" ]]; then
    cd "$src"
    rm -rf -- "$work"
  fi
}
trap cleanup EXIT
export TMPDIR="$work/" TMP="$work" TEMP="$work" XDG_CACHE_HOME="$work/cache"
export PYTHONPYCACHEPREFIX="$work/pycache" TORCH_HOME="$work/torch" PIP_CACHE_DIR="$work/pip"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1
export CLANG_MODULE_CACHE_PATH="$work/clang" HF_HOME="$work/hf" MPLCONFIGDIR="$work/mpl"
cd "$work"
root="$work/experiment"
mkdir -p "$root"/{models,results}
cp "$src"/*.py "$src/legacy.json" "$src/requirements.txt" "$src/reproduce.sh" "$root/"
cp -R "$src/encoder" "$src/weights" "$src/reference" "$root/"
cp "$src/models"/{atst,passt}_{tune,home}.safetensors "$root/models/"
for f in sources.csv partitions.csv extra_sources.json known_overlap.json; do
  cp "$src/results/$f" "$root/results/"
done
device="${DEVICE:-mps}"
python "$root/check.py"
python "$root/audit.py"
python "$root/fetch.py"
python "$root/newdata.py" meta
python "$root/parallel_data.py"
python "$root/prepare.py" real valid train
for view in raw gain; do
    python "$root/sound.py" legacy valid cal --device "$device" --view "$view"
done
python "$root/sound.py" atst valid cal train room extra --device "$device"
python "$root/sound.py" passt valid cal --device "$device"
python "$root/sound.py" beats valid cal --device "$device" --bs 8
python "$root/frozen.py" "$device" valid cal train room extra
python "$root/train.py" atst --device "$device"
python "$root/train.py" passt --mode general --device "$device"
python "$root/trees.py"
python "$root/freeze.py" fit
python "$root/encode.py" --device "$device"
python "$root/freeze.py" score
python "$root/evaluate.py"
python "$root/check.py" cpu
python "$root/evaluate.py" --check
python "$root/context.py"
python "$root/newdata.py" synth
DEVICE="$device" python "$root/synthetic.py"
python "$root/second.py"
python "$root/second.py" --check
python "$root/recheck.py"
if [[ "$device" == mps ]]; then
    python "$root/recheck.py" mps
fi
python "$root/control_check.py"
python "$root/errors.py"
python "$root/chart.py"
mkdir "$out"
cp -R "$root/." "$out/"
echo "Saved new run to $out"
