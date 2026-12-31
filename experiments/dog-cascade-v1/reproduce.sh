#!/usr/bin/env bash
# Never overwrite the reference run. Default is a fresh execution with the published weights.
set -euo pipefail
orig=$(cd "$(dirname "$0")" && pwd)
out=${1:?provide a new output directory}
mode=${2:-replay}
case "$mode" in replay|rules|train) ;; *) echo 'Use replay, rules or train' >&2;exit 1;; esac
case "$out" in /*) ;; *) out="$PWD/$out";; esac
[[ ! -e "$out" && ! -L "$out" ]] || { echo 'Output already exists' >&2;exit 1; }
base=${DOG_SCRATCH:-${TMPDIR:-/tmp}}
[[ -d "$base" && -w "$base" ]] || { echo 'Temporary directory unavailable' >&2;exit 1; }
work=$(mktemp -d "$base/dog-pair.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work/" TMP="$work" TEMP="$work" PYTHONPYCACHEPREFIX="$work/pyc" CLANG_MODULE_CACHE_PATH="$work/clang" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/mpl" KERAS_HOME="$work/keras" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root="$work/run"
mkdir -p "$root/results"
cp -R "$orig/"{inputs,src,tools,models,esp32,protocol.json,training_extension.json,reproduce.sh,requirements*.txt} "$root/"
cp "$orig/results/"{partitions.csv,windows.csv,sources.csv,extra_sources.json,adaptation.json} "$root/results/"
cd "$work"
run(){ local name=$1;shift;python -u "$root/tools/$name.py" "$@"; }
if [[ -n "${DOG_AUDIO:-}" ]];then
    [[ "$DOG_AUDIO" == /* ]]
    for name in strong_audios{,_tsv} test_audios{,_tsv} valid_audios{,_tsv} meta.tar.gz real.tar.gz fresh.tar.gz cat.zip;do
        test -e "$DOG_AUDIO/$name"
        ln -s "$DOG_AUDIO/$name" "$work/$name"
    done
    python -c 'import csv,pathlib,sys; assert all(pathlib.Path(row["path"]).is_file() for row in csv.DictReader(open(sys.argv[1])))' "$root/results/sources.csv"
fi
run fetch
run newdata meta cat
run parallel_data
bash "$root/tools/data.sh"
run extract valid cal train room extra mix cats
if [[ "$mode" == train ]];then
    run adapt
    run quantize
fi
run network
if [[ "$mode" == replay ]];then
    cp "$orig/results/"{mel_first_search.json,mel_search.json,raw_search.json,pulse_search.json} "$root/results/"
    cp "$orig/selection.json" "$root/"
else
    run train
    run pulse
    run freeze
    run export
    run golden
fi
run extract test fresh
run score
run evaluate
run evaluate --check
bash "$root/tools/smoke.sh"
if command -v "${CROSS_COMPILE:-xtensa-esp-elf-}gcc" >/dev/null;then run replay;fi
if test -f "$root/tools/chart.py";then run chart;fi
mkdir -p "$(dirname "$out")"
[[ ! -e "$out" && ! -L "$out" ]]
cp -R "$root" "$out"
echo "Wrote verified $mode results to $out"
