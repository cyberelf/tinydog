#!/usr/bin/env bash
# Download original data into a fresh scratch folder. Never overwrite the published run.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-evaluate}"
case "$mode" in train|evaluate) ;; *) echo 'Expected train or evaluate' >&2;exit 2;; esac
dest="${2:-$PWD/reproduced-$mode}"
if [ -e "$dest" ]; then echo "Output already exists: $dest" >&2; exit 2; fi
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
scratch="$(mktemp -d "$base/dog-teacher-rerun.XXXXXXXX")"
export TMPDIR="$scratch/" TMP="$scratch" TEMP="$scratch" XDG_CACHE_HOME="$scratch/cache" PYTHONPYCACHEPREFIX="$scratch/pycache" TORCH_HOME="$scratch/torch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
mkdir "$dest"
root="$(cd "$dest" && pwd)"
mkdir "$root/results" "$root/models"
cp "$src"/*.py "$src/protocol.json" "$root/"
cp -R "$src/reference" "$src/encoder" "$root/"
cp "$src/results/"{sources,windows,background,household}.csv "$root/results/"
echo "Scratch directory: $scratch"
cd "$scratch"
python "$root/fetch.py"
python "$root/data.py" train valid test
python "$root/background.py"
python "$root/holdout.py"
python "$root/download_eval.py"
python "$root/blind.py"
if [ "$mode" = train ]; then
    python "$root/fbank.py" train valid
    python "$root/beats.py" train valid
    python "$root/longview.py" train valid bg
    python "$root/quarter.py" train valid bg
    python "$root/train.py"
    python "$root/dense.py"
    python "$root/select_model.py"
else
    cp "$src/lock.json" "$root/"
    cp "$src/models/"* "$root/models/"
    python "$root/fbank.py" valid
    python "$root/beats.py" valid
    python "$root/longview.py" valid
    python "$root/quarter.py" valid
fi
python "$root/fbank.py" test clips desed
python "$root/beats.py" test clips desed
python "$root/longview.py" test desed
python "$root/quarter.py" test desed
python "$root/score_blind.py"
python "$root/grade.py"
python "$root/diagnose.py"
python "$root/check_audio.py"
python "$root/verify.py"
cd "$root"
if [[ "$scratch" == "$base"/dog-teacher-rerun.* ]]; then rm -rf -- "$scratch"; fi
printf 'Results saved in %s/results\n' "$root"
