#!/usr/bin/env bash
# Run from a fresh external scratch directory using the pinned Python dependencies.
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
export TMPDIR="$PWD/" TMP="$PWD" TEMP="$PWD" XDG_CACHE_HOME="$PWD/cache" PYTHONPYCACHEPREFIX="$PWD/pycache"
export KERAS_HOME="$PWD/keras" MPLCONFIGDIR="$PWD/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$P/fetch.py"
python "$P/prepare.py"
for f in 0 1 2 3 4; do
    python "$P/train.py" "$f"
    python "$P/export.py" "$f"
done
for n in pico wide; do python "$P/extra_cv.py" "$n"; done
python "$P/train.py" 7 teacher pico nano micro micro_kd tiny tiny_kd wide
python "$P/export.py" 7 pico nano micro micro_kd tiny tiny_kd wide
clang++ -std=c++17 -O2 "$P/check_frontend.cc" -o check
python "$P/report.py"
python "$P/noise_test.py"
python "$P/thresholds.py"
python "$P/verify.py"
