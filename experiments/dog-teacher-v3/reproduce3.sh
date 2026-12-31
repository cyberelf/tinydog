#!/usr/bin/env bash
# Evaluate a copy or retrain the V3 heads and students in a clean output directory.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-evaluate}"
case "$mode" in train|evaluate) ;; *) echo 'Expected train or evaluate' >&2;exit 2;; esac
dest="${2:-$PWD/reproduced-v3-$mode}"
if [ -e "$dest" ]; then echo "Output already exists: $dest" >&2;exit 2;fi
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
scratch="$(mktemp -d "$base/dog-teacher-v3-replay.XXXXXXXX")"
export TMPDIR="$scratch/" TMP="$scratch" TEMP="$scratch" XDG_CACHE_HOME="$scratch/cache" PYTHONPYCACHEPREFIX="$scratch/pycache" TORCH_HOME="$scratch/torch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 KERAS_HOME="$scratch/keras" MPLCONFIGDIR="$scratch/mpl" CLANG_MODULE_CACHE_PATH="$scratch/clang"
mkdir "$dest"
root="$(cd "$dest" && pwd)"
mkdir -p "$root/results" "$root/fitted" "$root/student/"{models,esp32,results}
cp "$src"/*.py "$src"/{protocol_v3,lock,protocol}.json "$root/"
cp -R "$src"/{reference,encoder,models,v2} "$root/"
cp "$src/results/"{sources,windows,background,household}.csv "$root/results/"
cp "$src/student/"*.py "$src/student/"*.cc "$root/student/"
cp "$src/student/esp32/"*.hpp "$root/student/esp32/"
echo "Scratch directory: $scratch"
cd "$scratch"
python "$root/fetch.py"
python "$root/data.py" train valid test
python "$root/background.py"
python "$root/holdout.py"
python "$root/download_eval.py"
python "$root/blind.py"
python "$root/newdata.py"
python "$root/scene.py"
python "$root/augment.py"
python "$root/negative.py"
python "$root/embed3.py" train valid test room cal mix cats extra clips desed fresh
python "$root/other_views.py" cal fresh
python "$root/reference_scores.py"
if [ "$mode" = train ]; then
    cp "$src/fitted/audioset.npz" "$root/fitted/"
    python "$root/fit3.py"
    python "$root/tags.py" valid cal room train mix cats extra bg
    python "$root/tag_head.py"
    python "$root/choose3.py"
else
    cp "$src/selection.json" "$root/"
    cp "$src/fitted/"* "$root/fitted/"
fi
python "$root/predict3.py"
python "$root/evaluate3.py"
python "$root/check_audio3.py"
python "$root/verify3.py"
s="$root/student"
python "$root/distill_data.py" --eval
if [ "$mode" = train ]; then
    python "$root/distill_data.py"
    python "$s/learn.py"
    python "$s/quantize.py"
    python "$s/levels.py"
    python "$s/levels.py" --export
    python "$s/embed.py"
else
    cp "$src/student/"{index,levels}.json "$s/"
    cp "$src/student/models/"*.tflite "$s/models/"
fi
python "$s/evaluate.py"
python "$s/evaluate.py" --levels
python "$s/check.py"
python "$s/verify.py"
cd "$root"
if [[ "$scratch" == "$base"/dog-teacher-v3-replay.* ]]; then rm -rf -- "$scratch";fi
printf 'Results in %s/results and %s/student/results\n' "$root" "$root"
