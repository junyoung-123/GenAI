#!/usr/bin/env bash
# Motion demo of an Isaac Sim asset made by sf_object.sh, run on its own for each object (the pipeline stops at the asset:
# articulated.usda with its joints / hinge and drives). Picks the demo by the asset the pipeline built:
#   hinged panel (artic/isaac/articulated.usda): tools/hinge_demo.py  - a probe presses the common pressable parts, the panel closes and opens
#   jointed parts (artic/articulated.usda):      tools/parts_demo.py  - the parts open one after another and close again
# Any other motion: write a script that opens the asset (its joints are /World/obj/joint_<part> or the panel hinge) and
# sets the drive targets, like these two.
#   usage: sf_demo.sh <work dir> <object name, as given to sf_object.sh> [extra args for the demo script]
#   writes <work dir>/artic/demo.mp4 (web-playable) and <work dir>/final/<name>_demo_final.mp4
set -euo pipefail
WD=$(realpath "$1"); PROMPT=$2; shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); T=$(bash "$ROOT/common/merge_tools.sh"); CONF=${SF_CONFIG:-$ROOT/sf_config.sh}; source "$CONF"
P=$SF_PY; ISAAC=$SF_ISAAC; export SF_ISAAC_ROOT=$(dirname "$SF_ISAAC")
NAME=$(echo "$PROMPT" | tr ' A-Z' '_a-z'); FD="$WD/final"; mkdir -p "$FD"; rm -f "$WD/artic/demo_raw.mp4"
DOME=$($P -c "import json, os; p = '$WD/artic/colour/colour.json'; print(json.load(open(p))['best_dome'] if os.path.exists(p) else 2000)")   # the pipeline's colour check (every object)
if [ -f "$WD/artic/isaac/articulated.usda" ]; then
  $ISAAC $T/hinge_demo.py "$WD/artic/isaac/articulated.usda" "$WD/artic/gs/gs_base.usdz" "$WD/artic/demo_raw.mp4" --dome "$DOME" --pt 64 "$@"
elif [ -f "$WD/artic/articulated.usda" ]; then
  $ISAAC $T/parts_demo.py "$WD/artic" "$WD/collision.ply" "$WD/object.usdz" "$WD/artic/demo_raw.mp4" --dome "$DOME" --pt 64 "$@"
else echo "no articulated asset in $WD/artic (rigid object, or sf_object.sh stage 16 not run)"; exit 1; fi
[ -f "$WD/artic/demo_raw.mp4" ] || { echo "demo failed (see the Isaac log above)"; exit 1; }   # Isaac exits 0 on a script error
$P -c "import imageio_ffmpeg, subprocess, sys; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', sys.argv[1], '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', sys.argv[2]], check=True)" "$WD/artic/demo_raw.mp4" "$WD/artic/demo.mp4"
cp "$WD/artic/demo.mp4" "$FD/${NAME}_demo_final.mp4"; echo "demo -> $FD/${NAME}_demo_final.mp4"
