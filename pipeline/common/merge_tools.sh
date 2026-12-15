#!/usr/bin/env bash
# The tools of all pipelines (common/, general/, deform/, hotel_scene/) copied into ONE folder, which the scripts run and send to the
# server: the tools import each other by name (sf_vlm, soft_shape, soft_fill ...) and the server runs them from one folder.
# Prints that folder. Usage: T=$(bash common/merge_tools.sh)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); OUT=$ROOT/.tools; mkdir -p "$OUT"
for d in common general deform hotel_scene; do cp -r "$ROOT/$d/tools/." "$OUT/"; done
echo "$OUT"
