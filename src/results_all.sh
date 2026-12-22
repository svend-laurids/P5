#!/usr/bin/env bash

set -e

for folder in ../experiments/*/; do
    if [[ -f "${folder}grid.json" ]]; then
        name=$(basename "$folder")
        echo "Processing: $name"
        uv run python results.py --folder "$name"
    fi
done

echo "All results updated."
