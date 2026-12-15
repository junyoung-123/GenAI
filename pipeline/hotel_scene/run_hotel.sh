#!/usr/bin/env bash
# Hotel room, simplified pipeline: ONE product photo + its measured size / weight (product page) per object -> Isaac assets -> one scene.
#   usage: bash run_hotel.sh <folder with the photos> <work dir>
#   photos (not in this repository: shop product photos, see README): hotel_mattress.jpg, hotel_pillow.jpg, hotel_duvet_flat.jpg,
#   hotel_nightstand.jpg, hotel_duvet.jpg (the lamp in it). Each object takes 4-10 min; one after another (one server GPU job, one Isaac job).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); I=$(realpath "$1"); W=$(realpath -m "$2"); mkdir -p "$W"
run(){ local s=$1 o=$2 img=$3 nm=$4; shift 4; env "$@" bash "$s" "$I/$img" "$nm" "$W/hotel_$o" > "$W/hotel_$o.log" 2>&1; echo "$o exit $?"; }
D=$ROOT/deform/sf_deform.sh; O=$ROOT/general/sf_object.sh
run $D mattress   hotel_mattress.jpg   "mattress"       SF_SIZE_MM=1524,2019,318 SF_MASS_KG=40.2 SF_MASS_SRC="product sheet: Beautyrest Black Hotel Cornerstone Suite queen, 88.55 lb"
run $D pillow     hotel_pillow.jpg     "pillow"         SF_SIZE_MM=508,711,0
run $D comforter  hotel_duvet_flat.jpg "down comforter" SF_SIZE_MM=2235,2489,0 SF_MASS_KG=2.18 SF_MASS_SRC="product sheet: L.L.Bean Box-Stitch Goose Down Comforter, Warm, Queen, approx. 4.8 lb"
run $O nightstand hotel_nightstand.jpg "nightstand"     SF_SIZE_MM=610,406,660 SF_MASS_KG=14.2 SF_MASS_SRC="product sheet: Amherst Nightstand, 31.3 lb"
run $O lamp       hotel_duvet.jpg      "lamp"           SF_SIZE_MM=0,0,622 SF_MASS_KG=4.2 SF_MASS_SRC="similar product: Bella brass and marble arc table lamp, 4.2 kg (its height also used)"
python3 - "$ROOT/../scenes/hotel_room.json" "$W" > "$W/hotel_room.json" <<'PY'
import json, sys; L = json.load(open(sys.argv[1]))
for o in L['objects']: o['wd'] = sys.argv[2] + '/' + o['wd'].split('/')[-1]
print(json.dumps(L, indent=1))
PY
bash "$HERE/run_scene.sh" "$W/hotel_room.json" "$W/hotel_room" --seconds 8 > "$W/hotel_room.log" 2>&1; echo "room exit $?"
