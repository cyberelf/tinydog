#!/usr/bin/env bash
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${TMPDIR:?point TMPDIR at a private scratch directory}"
stage=$(mktemp -d "$TMPDIR/dogcheck.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for d in "$ROOT"/generated/* "$ROOT"/stream/*; do
    [[ -f "$d/dog.c" ]] || continue
    extra=()
    case "$d" in */stream/*) extra=(-DFEED) ;; esac
    printf '%s ' "${d#"$ROOT/"}"
    "${CC:-clang}" -std=c99 -O1 -fsanitize=undefined,address -fno-sanitize-recover=all -Wall -Wextra -Werror "${extra[@]}" -I"$d" "$d/dog.c" "$ROOT/tools/selftest.c" -o "$stage/check"
    "$stage/check"
    "${CC:-clang}" -std=c99 -O2 -I"$d" -c "$d/dog.c" -o "$stage/core.o"
    "${CXX:-clang++}" -std=c++17 -I"$d" "${extra[@]}" -x c++ -c "$ROOT/tools/selftest.c" -o "$stage/use.o"
    "${CXX:-clang++}" "$stage/use.o" "$stage/core.o" -o "$stage/link"
    "$stage/link" >/dev/null
done
