#!/usr/bin/env bash
# Run from a separate working directory. All derived artifacts go to its new reproduced/ subfolder.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-evaluate}"
case "$mode" in evaluate|train) ;; *) echo 'Use evaluate or train' >&2; exit 2;; esac
root="$PWD/reproduced"
mkdir "$root"
mkdir "$root/results" "$root/models"
cp "$src"/*.py "$root/"
cp -R "$src/encoder" "$root/"
cp "$src/results/"{sources.csv,windows.csv,previous.npz} "$root/results/"
python "$root/fetch.py"
if [ "$mode" = train ]; then
    python "$root/data.py" train valid
    python "$root/conv.py" 720
    python "$root/fbank.py" valid train
    python "$root/beats.py" valid train
    python "$root/head.py"
    python "$root/beats.py" --mirror valid train
    python "$root/head.py" --mirror
    python "$root/selection.py"
    python "$root/score.py" train valid test alert
else
    cp "$src/lock.json" "$root/"
    cp "$src/models/"* "$root/models/"
    cp "$src/results/"{windows_train.npz,windows_valid.npz,alert_valid.npz} "$root/results/"
    python "$root/score.py" test alert
fi
python "$root/report.py"
python "$root/details.py"
printf 'Results saved in %s/results\n' "$root"
