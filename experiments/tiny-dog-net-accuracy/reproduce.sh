#!/usr/bin/env bash
# Run in an isolated directory with an activated Python 3.11 environment.
# All generated results are stored in a new copy, leaving this release intact.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
mode="${1:-evaluate}"
case "$mode" in
  train|evaluate) ;;
  *) printf 'Usage: bash reproduce.sh [evaluate|train]\n' >&2; exit 1 ;;
esac
if [ -e reproduced ]; then
  printf 'Use a fresh directory. Existing reproduced/ was left untouched.\n' >&2
  exit 1
fi
root="$PWD/reproduced"
mkdir -p "$root"/{results,models,weights}
cp "$src"/*.py "$src"/*.json "$src/check_frontend.cc" "$root/"
cp -R "$src/esp32" "$src/baseline" "$root/"
cp "$src"/results/{windows.csv,sources.csv,more.csv,selection.json,alerts.json,temporal.json} "$root/results/"
python "$root/fetch.py"
python "$root/extend.py"
for task in breed detect extra; do python "$root/audio_data.py" "$task"; done
if [ "$mode" = train ]; then
  python "$root/pitch.py" breed
  # The released list includes every ablation, independent of its rank.
  while read -r name; do
    python "$root/breed.py" "$name"
  done < <(python -c 'import json; print(*json.load(open("reproduced/results/selection.json"))["breed_trials"],sep="\n")')
  python "$root/detect.py" 516 slim-mel-frame fast-local-frame large-mel-frame micro-mel-plain deep-edge-frame
  python "$root/detect.py" 134 fast-level-frame slim-volume-frame mid-level-frame light-level-frame
  if [ ! -s yam-full.h5 ]; then
    curl --fail --location --retry 3 --output yam-full.h5 https://storage.googleapis.com/audioset/yamnet.h5
  fi
  python "$root/teacher_features.py"
  python "$root/teacher.py"
  python "$root/detect.py" 134 fast-level-kd light-level-kd
  python "$root/qd.py"
  python "$root/refit.py"
  for model in "$root"/models/*.tflite; do
    cp "$(basename "$model" .tflite).npz" "$root/weights/"
  done
  python "$root/temporal.py"
else
  cp "$src"/models/*.tflite "$root/models/"
fi
c++ -O2 -std=c++17 "$root/check_frontend.cc" -o check
python "$root/event.py" calibrate
python "$root/deploy.py"
python "$root/evaluate.py"
python "$root/multiclip.py"
python "$root/stream_test.py"
python "$root/event.py" evaluate
python "$root/check_device.py"
printf 'Results saved in %s/results\n' "$root"
