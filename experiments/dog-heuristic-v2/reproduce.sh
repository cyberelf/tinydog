#!/usr/bin/env bash
# Rebuild in a private scratch directory, preserve the reference release.
set -euo pipefail
orig=$(cd "$(dirname "$0")" && pwd)
out=${1:?provide a new output directory}
[[ ! -e "$out" && ! -L "$out" ]] || { echo "Output exists" >&2; exit 1; }
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
[[ -d "$base" && -w "$base" ]] || { echo "Scratch directory unavailable" >&2; exit 1; }
stage=$(mktemp -d "$base/dog-symbolic-rebuild.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
export TMPDIR="$stage/" TMP="$stage" TEMP="$stage" XDG_CACHE_HOME="$stage/cache" PYTHONPYCACHEPREFIX="$stage/pyca" CLANG_MODULE_CACHE_PATH="$stage/modules" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=${PYTHON:-python3}
"$py" -c 'import numpy,scipy,soundfile,requests; import sys; assert sys.version_info>=(3,11)'
command -v "${CROSS_COMPILE:-xtensa-esp-elf-}gcc"
root="$stage/rebuild"
mkdir -p "$root/results" "$root/generated"
cp -R "$orig/src" "$orig/tools" "$orig/protocol.json" "$orig/requirements.txt" "$orig/reproduce.sh" "$root/"
cp "$orig/results/"{sources.csv,windows.csv,partitions.csv,extra_sources.json} "$root/results/"
cd "$stage"
run() { local script=$1;shift;"$py" -u "$root/tools/$script.py" "$@"; }
if [[ -n "${DOG_AUDIO:-}" ]];then
    # Cached inputs are read only. Never download into a possibly incomplete cache.
    for i in strong_audios{,_tsv} test_audios{,_tsv} valid_audios{,_tsv} real.tar.gz fresh.tar.gz cat.zip meta.tar.gz;do
        test -e "$DOG_AUDIO/$i"
        ln -s "$DOG_AUDIO/$i" "$stage/$i"
    done
    "$py" -c 'import pathlib,csv,sys; assert all(pathlib.Path(r["path"]).is_file() for r in csv.DictReader(open(sys.argv[1])))' "$root/results/sources.csv"
fi
run fetch
run newdata real fresh meta cat
run prepare6 valid train real test fresh audit
run home_cal
run test_engine
run dsp
run search
run discover
run search --spectrum
run discover --spectrum
run peak_gp
run tiny
run fit sprout bud sprig time plain pulse burst lagmix varied
# Build shared validation/calibration FFT caches once, before parallel readers.
"$py" -c 'import sys;sys.path.insert(0,sys.argv[1]);from dsp import waves;waves("valid",True);waves("cal",True)' "$root/tools"
run fit motion spectral >motion.log 2>&1 & x=$!
run fit delta harmonic >delta.log 2>&1 & y=$!
run fit contour focus >contour.log 2>&1 & z=$!
run fit tempo
wait "$x" || { tail -30 motion.log;exit 1; }
wait "$y" || { tail -30 delta.log;exit 1; }
wait "$z" || { tail -30 contour.log;exit 1; }
run select_gp
run freeze
run score
if [[ -n "${DOG_H1:-}" ]]; then run evaluate --previous "$DOG_H1"; else run evaluate; fi
run evaluate --check
run diagnose
run progress
run check_audio
run deploy
run recheck_size
bash "$root/tools/check_c.sh"
bash "$root/tools/check_port.sh"
run comparison
mkdir -p "$(dirname "$out")"
[[ ! -e "$out" && ! -L "$out" ]]
cp -R "$root" "$out"
echo "Verified rebuild written to $out"
