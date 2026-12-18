#!/usr/bin/env bash
# The snack pipeline's tools: all the other pipelines' tools (common/merge_tools.sh), then snack/tools/ on top (its newer soft_shape,
# deform_prior, soft_demo, gs_to_scene, gs_render_views and its own tools), in a folder of its own: the other pipelines run unchanged.
# Prints that folder. Usage: T=$(bash snack/merge_tools.sh)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); BASE=$(bash "$ROOT/common/merge_tools.sh")
OUT=$HERE/.tools; mkdir -p "$OUT"; cp -r "$BASE/." "$OUT/"; cp -r "$HERE/tools/." "$OUT/"
echo "$OUT"
