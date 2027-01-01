#!/bin/bash
# Use the existing V1 ESP-IDF project configured under $T/esp.
set -euo pipefail
cd "$T/esp"
while read -r name; do
    dir="$T/$name"
    out="$dir/firmware"
    mkdir -p "$out/bootloader" "$out/partition_table"
    cp "$dir/params.hpp" "$dir/dog.tflite" model/
    ninja -C build -j 8 > "$T/$name-build.log" 2>&1 || { tail -12 "$T/$name-build.log"; exit 1; }
    cp build/{tinydog90.bin,flash_args} "$out/"
    cp build/bootloader/bootloader.bin "$out/bootloader/"
    cp build/partition_table/partition-table.bin "$out/partition_table/"
    python -m esp_idf_size build/tinydog90.map > "$out/size.txt"
    echo "$name"
    python "$E/dog-esp32-v1/tools/boot.py" build
    cp build/boot.txt "$out/"
done < <(python -c 'import json,os; print("\n".join(r["name"] for r in json.load(open(os.environ["T"]+"/frozen.json"))["models"].values()))')
