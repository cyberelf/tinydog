#!/usr/bin/env bash
# Rebuild in a new staging directory. Do not overwrite a released model or recorded evaluation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?provide a new output directory}
[[ ! -e "$out" ]] || { echo "Output already exists" >&2; exit 1; }
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
[[ -d "$base" && -w "$base" ]] || { echo "Scratch volume unavailable" >&2; exit 1; }
work=$(mktemp -d "$base/dog-eval.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work/" TMP="$work" TEMP="$work" XDG_CACHE_HOME="$work/cache" PYTHONPYCACHEPREFIX="$work/pycache" CLANG_MODULE_CACHE_PATH="$work/modules" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
compiler=${CROSS_COMPILE:-xtensa-esp-elf-}gcc
command -v "$compiler" >/dev/null
py=${PYTHON:-python3}
"$py" -c 'import numpy, scipy, requests, soundfile, hashlib; assert hasattr(hashlib,"file_digest")'
root="$work/rebuild"
mkdir -p "$root/generated" "$root/results"
cp -R "$here/src" "$here/tools" "$here/protocol.json" "$here/requirements.txt" "$root/"
cp "$here/results/"{sources.csv,partitions.csv,extra_sources.json,windows.csv} "$root/results/"
cd "$work"
run() { local script=$1; shift; "$py" -u "$root/tools/$script.py" "$@"; }
run fetch
run newdata meta real fresh cat
run prepare6 valid train real test fresh audit
run home_cal
run dsp valid train room extra mix cats
run seeds
run evolve nano micro four eight full
run pico
run pico --peak
run freeze
run score
if [[ -n "${DOG_V5:-}" ]]; then run evaluate --previous "$DOG_V5"; else run evaluate; fi
run streaming
run comparison
run check_audio
run evaluate --check
run recheck_size
bash "$root/tools/check_c.sh"
mkdir -p "$(dirname "$out")"
[[ ! -e "$out" ]]
cp -R "$root" "$out"
echo "Verified rebuild in $out"
