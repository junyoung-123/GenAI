#!/usr/bin/env bash
# Hotel room (or any layout): the pipeline assets of each object placed and simulated together in Isaac Sim (tools/scene_compose.py).
#   usage: bash run_scene.sh <layout.json (scenes/hotel_room.json: each object's "wd" = its pipeline work dir)> <out dir> [--seconds 8] [--pt 0]
#   The objects first: general/sf_object.sh (rigid, one photo) and deform/sf_deform.sh (deformable, one photo); see run_hotel.sh.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); T=$(bash "$ROOT/common/merge_tools.sh"); source "${SF_CONFIG:-$ROOT/sf_config.sh}"
LAY=$1; OUT=$2; shift 2; mkdir -p "$OUT"; flock /tmp/sf_isaac.lock $SF_ISAAC "$T/scene_compose.py" "$LAY" "$OUT" "$@"
