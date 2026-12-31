#!/usr/bin/env bash
# Run from the documented Python environment and put all scratch files on Ext.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
mkdir -p "$base"
work="$(mktemp -d "$base/dog-level-replay.XXXXXXXX")"
cleanup() { if [[ "$work" == "$base"/dog-level-replay.* ]]; then rm -rf -- "$work"; fi; }
trap cleanup EXIT
export TMPDIR="$work/" TEMP="$work" TMP="$work" XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/torch" PYTHONPYCACHEPREFIX="$work/pycache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
dest="${1:-$PWD/scores-replay}"
mkdir "$dest"
dest="$(cd "$dest" && pwd)"
cd "$work"
python "$src/sources.py" valid test cal
python "$src/runner.py" valid --dest "$dest"
python "$src/stats.py" lock --dest "$dest"
python "$src/runner.py" test cal --dest "$dest"
python "$src/stats.py" report --dest "$dest"
python "$src/duration.py" valid test --dest "$dest"
python "$src/stats.py" check --dest "$dest"
python "$src/duration.py" valid test --dest "$dest" --check
