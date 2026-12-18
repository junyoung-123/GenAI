#!/usr/bin/env bash
# Snacks: each pack photographed twice with a phone (front, then turned over: back) -> Isaac rigid assets (mesh + 3DGS); the potato
# crisp pack also as a soft body pressed by a finger (its contents, VLM: hard crackers, 4/5 full -> only its air gives).
#   usage: bash run_snacks.sh <folder with the photos> <work dir>
#   photos (not in this repository: the user's own): potato_crisp_front.jpg / _back.jpg, crown_sando_front.jpg / _back.jpg,
#   mms_front.jpg / _back.jpg. Sizes: the potato crisp pack's long side 85 mm (a guess), the others measured against it in one photo;
#   thickness along the camera's line of sight from web clues and the photos (one photo does not measure it). 3-8 min an object.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); I=$(realpath "$1"); W=$(realpath -m "$2"); mkdir -p "$W"
run(){ local s=$1 o=$2 nm=$3 pre=$4; shift 4; env SF_BACK_PHOTO="$I/${o}_back.jpg" "$@" bash "$s" "$I/${o}_front.jpg" "$nm" "$W/${pre}_$o" > "$W/${pre}_$o.log" 2>&1; echo "$o exit $?"; }
O=$HERE/sf_object.sh; D=$HERE/sf_deform.sh
run $O potato_crisp "snack pack"        snack SF_LONG_MM=85 SF_VIEW_DEPTH_MM=10 SF_MASS_KG=0.015 SF_MASS_SRC="package: one bag 15 g"
run $O crown_sando  "cookie snack pack" snack SF_LONG_MM=79 SF_VIEW_DEPTH_MM=20 SF_MASS_KG=0.020 SF_MASS_SRC="package: one serving 20 g"
run $O mms          "candy bag"         snack SF_LONG_MM=84 SF_VIEW_DEPTH_MM=6
run $D potato_crisp "snack pack"        snack_soft SF_LONG_MM=85 SF_VIEW_DEPTH_MM=10 SF_MASS_KG=0.015 SF_MASS_SRC="package: one bag 15 g"
