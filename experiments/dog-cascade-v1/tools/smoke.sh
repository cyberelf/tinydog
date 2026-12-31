#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d "${TMPDIR:?set a private temporary directory}/dog_c.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
for r in 0 1;do
    flags=(-Wall -Wextra -Werror -ffp-contract=off -O2 -fsanitize=address,undefined -fno-sanitize-recover=all "-I$root/esp32/main" "-DDOG_RAW=$r")
    "${CC:-clang}" -std=c99 "${flags[@]}" -c "$root/esp32/main/gate.c" -o "$dir/g.o"
    for p in accuracy adapted compact;do
        "${CXX:-clang++}" -std=c++17 "${flags[@]}" "-I$root/esp32/profiles/$p" "$dir/g.o" "$root/tools/smoke.cc" -o "$dir/test"
        "$dir/test"
    done
done
