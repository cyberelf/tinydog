#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/../esp32" && pwd)
: "${TMPDIR:?provide a private scratch directory}"
stage=$(mktemp -d "$TMPDIR/port.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for tier in tiny micro four eight; do
    flags=(-std=c99 -O2 -fno-builtin -DDOG_TEST_MAIN -Wall -Wextra -Werror -I"$base/$tier")
    "${CC:-clang}" "${flags[@]}" -fsanitize=address,undefined -fno-sanitize-recover=all "$base/$tier/dog.c" "$base/portcheck.c" -o "$stage/run"
    "$stage/run"
    printf '%s passed 175 frames and 6 reference scores\n' "$tier"
done
