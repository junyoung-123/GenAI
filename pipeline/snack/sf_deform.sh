#!/usr/bin/env bash
# Deformable objects (paper, card, cloth, towel, rubber mat): the same capture and the same sf_object.sh up to the PBR mesh and
# the Gaussians (stages 1-13: frames, masks, metric cameras, AI shape fitted to the frames, Gaussians trained on the frames,
# photo-baked texture), then instead of rigid parts and joints:
#   1. kind of sheet (VLM, photos of this capture) -> material priors per kind (general knowledge, marked)  deform_prior.py
#   2. simulation sheet: one surface at the middle of the fitted slab, textured from the top                sheet_mesh.py
#   3. Gaussians bound to the sheet's triangles (follow any deformation)                                     gs_bind_sheet.py bind
#   4. bend stiffness calibrated: a strip of the same mesh spacing on a ridge (Peirce cantilever) in the simulator, rescaled
#      until its bending length matches the kind's (the discrete sheet does not follow plate theory)    cloth_demo.py --calib
#      then the Isaac Sim surface deformable asset + drape demo (bar, table), vertices per frame          cloth_demo.py
#   5. the Gaussians rendered along the simulated motion from the same cameras                               gs_bind_sheet.py render
# The object is captured lying flat (its rest shape); nothing about the object is written here.
#   usage: sf_deform.sh <capture | ONE photo of the sheet lying flat (.jpg/.png)> <object name, e.g. "a4 paper"> <work dir>
#   env SF_KIND=paper|card|thin cloth|...: the kind given (no VLM); SF_KIND=book: an open book / notebook, its leaves flipped one by one (book_from_photo.py, book_demo.py);
#       a volume kind (padded garment, cushion, plush toy): AI shape from the photo (Hunyuan3D) as a volume deformable, or for a hollow kind (padded garment) its surface as a thick-cloth shell (soft_demo.py), SF_LONG_MM = its longer side (prior)
#   measured (optional, replace the priors; marked measured): SF_SIZE_MM="W,D,H" its size in mm (a product sheet, a tape; 0 = not measured: from the shape's
#       proportions; a sheet: W across the photo, D up it), SF_MASS_KG its weight (SF_MASS_SRC: where it is from). A volume object heavier than one hand lifts
#       and shakes (SF_MASS_KG or the VLM's weight > 10 kg: a mattress) is pressed by a hand instead (soft_demo.py --scene press); SF_SOFT_ARGS: other demo options
#   also: final/<name>_mesh_deform.mp4 (the simulation mesh deforming), <name>_sim_and_mesh.mp4 (Isaac above, mesh below)
#   one photo of a volume object: SF_BACK_PHOTO=<photo> the same object turned over (its back; optional)
#   one photo: the sheet from its four corners (sheet_from_photo.py, size a standard-size prior or SF_SHEET_ARGS="--size-mm W,H"), Isaac only (no Gaussians)
#   writes <work dir>/deform/{prior.json, sheet/, binding.npz, cloth.usda, demo.mp4, traj.npz, demo_gs.mp4}, final/<name>_cloth_demo.mp4
set -euo pipefail
CAPIN=$1; PROMPT=$2; WD=$(realpath -m "$3"); HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); T=$(bash "$HERE/merge_tools.sh")
CONF=${SF_CONFIG:-$ROOT/sf_config.sh}; source "$CONF"
NAME=$(echo "$PROMPT" | tr ' A-Z' '_a-z'); D=$WD/deform; FD=$WD/final; mkdir -p "$D" "$FD"
PHOTO=0; case "${CAPIN,,}" in *.jpg|*.jpeg|*.png|*.heic|*.webp) PHOTO=1;; esac             # ONE photo of a flat sheet (no capture): sheet from the photo, no Gaussians
if [ $PHOTO = 1 ]; then mkdir -p "$WD/photoviews"; $SF_PY -c "from PIL import Image, ImageOps; ImageOps.exif_transpose(Image.open('$CAPIN')).convert('RGB').save('$WD/photoviews/000000.png')"
elif [ -z "${SF_SKIP_OBJECT:-}" ]; then SF_TO=13 bash "$HERE/sf_object.sh" "$CAPIN" "$PROMPT" "$WD"; fi   # shape, Gaussians, texture (stages 1-13)
SRV=$SF_SERVER; PORT=$SF_PORT; SD=$SF_SRV_WORK/$(basename "$WD"); ST="\$HOME/$SF_SRV_TOOLS"; SSH="ssh -p $PORT $SRV"
GPY=${SF_PY_GS:-$HOME/miniforge3/envs/da3/bin/python}                                         # local gsplat env
echo "== $(date +%T) [d1] kind of sheet and material priors (VLM, photos)"
PH=$(ls "$WD"/photoviews/[0-9]*.png | awk 'NR % 20 == 1' | head -4 | xargs -n1 basename | sed "s|^|photoviews/|" | tr '\n' ' ')
eval rsync -a -e "'ssh -p $PORT'" "$WD/photoviews" $SRV:$SD/ && rsync -a -e "ssh -p $PORT" "$T/deform_prior.py" $SRV:$SF_SRV_TOOLS/
KARG=""; [ -n "${SF_KIND:-}" ] && KARG="--kind '$SF_KIND'"                                    # kind given by the user (e.g. SF_KIND=paper): the VLM only estimates the numbers
( flock 9; $SSH "cd ~/$SD && $SF_SRV_PY $ST/deform_prior.py '$PROMPT' prior.json $PH $KARG" ) 9>/tmp/sf_srv.lock | grep "deform-prior"; rsync -a -e "ssh -p $PORT" $SRV:$SD/prior.json "$D/"
$SF_PY -c "import json, sys; d = json.load(open('$D/prior.json')); sys.exit(0 if d['deformable'] else 1)" || { echo "not deformable (VLM: $($SF_PY -c "import json; d = json.load(open('$D/prior.json')); print(d.get('rigid_reason') or d['kind'])")): use sf_object.sh"; exit 1; }
[ -n "${SF_MASS_KG:-}" ] && $SF_PY $T/deform_prior.py --measured "$D/prior.json" "$SF_MASS_KG" "${SF_MASS_SRC:-given}"   # measured weight replaces the VLM's
KIND=$($SF_PY -c "import json; d = json.load(open('$D/prior.json')); print('volume' if d.get('volume') else d['kind'])")
SZ2=""; [ -n "${SF_SIZE_MM:-}" ] && SZ2="--size-mm $(echo "$SF_SIZE_MM" | cut -d, -f1,2)"    # a sheet: W across the photo, D up it (measured)
FR=$($SF_PY -c "import json; print(1 if json.load(open('$D/prior.json'))['material'].get('flat') == 'rect' else 0)")   # the kind laid flat is a rectangle (comforter)
SZ2="$SZ2 --flat-rect $FR --max-spacing-mm $($SF_PY -c "import json; m = json.load(open('$D/prior.json'))['material']; print(round(1000 * m.get('bending_length_m', 1) / 3, 1))")"   # a third of the bending length (calibration strip)
srvmask(){ local im=${3:-photo.png}; $SSH "rm -f ~/$SD/$2"   # SAM3 mask of <prompt> in <image>; SAM3 does not know the name (a product name): the VLM says what it looks like, SAM3 is asked for that
  ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY $ST/mask_one_sam3.py $im $2 --prompt '$1'" | grep "sam3-one" ) 9>/tmp/sf_srv.lock || true
  if ! $SSH "test -s ~/$SD/$2"; then local p2; p2=$( ( flock 9; $SSH "cd ~/$SD && $SF_SRV_PY $ST/sam_name_vlm.py '$1' $im" | tail -1 ) 9>/tmp/sf_srv.lock); echo "   SAM3 found no '$1' in $im: asked for '$p2' (VLM, from the photo)"
    ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY $ST/mask_one_sam3.py $im $2 --prompt '$p2'" | grep "sam3-one" ) 9>/tmp/sf_srv.lock || true; fi
  rsync -a -e "ssh -p $PORT" $SRV:$SD/$2 "$D/"
  case "$2" in photo_mask.png|back_mask.png) local li; [ "$im" = back.png ] && li="$WD/photoviews/back.png" || li="$PIMG"   # a part SAM3 left out (a printed bar at the edge): back in
    [ -s "$D/$2" ] && $SF_PY $T/mask_close.py "$li" "$D/$2" && rsync -a -e "ssh -p $PORT" "$D/$2" $SRV:$SD/;; esac; }
FF=$($SF_PY -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"); SHEET="$D/sheet"
PIMG="$WD/photoviews/000000.png"                                                    # the photo the shape and texture come from
if [ $PHOTO = 1 ]; then rsync -a -e "ssh -p $PORT" $T/mask_one_sam3.py $T/depth_one_da3.py $T/hunyuan_one.py $T/hunyuan_paint.py $T/photo_holder.py $T/sam_name_vlm.py $T/vlm_view_depth.py $T/sf_vlm.py $SRV:$SF_SRV_TOOLS/ && rsync -a -e "ssh -p $PORT" "$PIMG" $SRV:$SD/photo.png
  echo "== $(date +%T) [d1b] what it hangs on / is held by inside its outline (VLM) -> taken out of the photo (SAM3 + inpainting)"
  HOLD=$( ( flock 9; $SSH "cd ~/$SD && $SF_SRV_PY $ST/photo_holder.py photo.png '$PROMPT'" ) 9>/tmp/sf_srv.lock | grep "photo-holder" | tail -1 | sed 's/.*\] //' || true); echo "   holder: ${HOLD:-none}"
  if [ -n "$HOLD" ] && [ "$HOLD" != none ]; then
    ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY $ST/mask_one_sam3.py photo.png holder_mask.png --prompt '$HOLD' --pieces 1" | grep "sam3-one" ) 9>/tmp/sf_srv.lock \
      && rsync -a -e "ssh -p $PORT" $SRV:$SD/holder_mask.png "$D/" && $SF_PY $T/photo_clean.py "$PIMG" "$D/holder_mask.png" "$D/photo_clean.png" \
      && PIMG="$D/photo_clean.png" && rsync -a -e "ssh -p $PORT" "$PIMG" $SRV:$SD/photo.png; fi; fi
if [ $PHOTO = 1 ] && [ "$KIND" = volume ]; then                                         # soft object WITH volume (padded jacket, cushion ...)
  echo "== $(date +%T) [d2] AI shape from the photo (SAM3 mask -> Hunyuan3D 2.1, server) -> scaled, the photo's camera fitted; texture: the photo where it sees, the AI texture (Hunyuan3D-Paint, same photo) elsewhere"
  srvmask "$PROMPT" photo_mask.png; BKA=""
  if [ -n "${SF_BACK_PHOTO:-}" ]; then                                                   # the object turned over (its back): that photo on the back (soft_shape.py --back)
    $SF_PY -c "from PIL import Image, ImageOps; ImageOps.exif_transpose(Image.open('$SF_BACK_PHOTO')).convert('RGB').save('$WD/photoviews/back.png')"; rsync -a -e "ssh -p $PORT" "$WD/photoviews/back.png" $SRV:$SD/back.png
    srvmask "$PROMPT" back_mask.png back.png; [ -s "$D/back_mask.png" ] && BKA="--back $WD/photoviews/back.png --back-mask $D/back_mask.png"; fi
  ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY_HY $ST/hunyuan_one.py photo.png photo_mask.png hy" | grep "hunyuan-one" ) 9>/tmp/sf_srv.lock
  SHL=$($SF_PY -c "import json; print(int(bool(json.load(open('$D/prior.json'))['material'].get('shell'))))")   # hollow (garment): simulated as ONE welded cloth surface
  if [ $SHL = 0 ]; then ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY_HY $ST/hunyuan_paint.py hy" | grep "hunyuan-paint" ) 9>/tmp/sf_srv.lock || true; fi
  ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY $ST/depth_one_da3.py photo.png photo_mask.png photo_depth.npz" | grep "da3-one" ) 9>/tmp/sf_srv.lock   # the photo's depth: the shape's front or back
  mkdir -p "$D/hy"; rsync -a -e "ssh -p $PORT" $SRV:$SD/hy/ "$D/hy/"; rsync -a -e "ssh -p $PORT" $SRV:$SD/photo_depth.npz "$D/"
  if [ -n "${SF_SIZE_MM:-}" ]; then SZ="--size-mm $SF_SIZE_MM"; else SZ="--long-mm ${SF_LONG_MM:?one photo has no scale: give SF_SIZE_MM (measured W,D,H mm) or SF_LONG_MM (the longest side, mm)}"; fi
  if [ -z "${SF_SIZE_MM:-}" ]; then VD=${SF_VIEW_DEPTH_MM:-$( ( flock 9; $SSH "cd ~/$SD && $SF_SRV_PY $ST/vlm_view_depth.py '$PROMPT' $SF_LONG_MM photo.png $( [ -n "$BKA" ] && echo back.png )" | tail -1 ) 9>/tmp/sf_srv.lock)}   # depth along the line of sight: given (SF_VIEW_DEPTH_MM), else a VLM prior
    echo "   along the camera's line of sight: $VD mm ($( [ -n "${SF_VIEW_DEPTH_MM:-}" ] && echo given || echo 'VLM, the photo(s)'))"; SZ="$SZ --view-depth-mm $VD"; fi
  $SF_PY $T/soft_shape.py "$D/hy/shape.glb" "$PIMG" "$D/photo_mask.png" "$D/shape" $SZ --paint "$D/hy/shape_paint.glb" --depth "$D/photo_depth.npz" --atlas $((1 - SHL)) $BKA | grep "soft-shape"
  if [ "$($SF_PY -c "import json; print(int(bool(json.load(open('$D/prior.json'))['material'].get('shell'))))")" = 1 ]; then   # hollow (garment): a thick-cloth shell
    echo "== $(date +%T) [d4a] hollow: weight over the shape's surface -> g per m2; bend stiffness calibrated in the simulator (strip of the shape's mesh spacing on a ridge)"
    $SF_PY $T/deform_prior.py --area "$D/prior.json" "$D/shape/shape.npz"
    for i in 1 2 3 4 5 6 7 8; do flock /tmp/sf_isaac.lock $SF_ISAAC $T/cloth_demo.py "$D/shape" "$D/prior.json" "$D/calib" --calib 1 --seconds 4 | grep "\[cloth\] cantilever" || true
      $SF_PY $T/deform_prior.py --update "$D/prior.json" "$D/calib/cantilever.json" && break; done; fi
  SCN=$($SF_PY -c "import json; m = json.load(open('$D/prior.json'))['material']; print('press' if m.get('mass_kg', 0) > 10 else m.get('demo', 'lift'))")   # > 10 kg: one hand does not lift and shake it
  echo "== $(date +%T) [d4] Isaac Sim soft object (volume, or hollow shell): scene $SCN (lift: by the top edge, shaken, let go; press: a hand presses its top)"
  flock /tmp/sf_isaac.lock $SF_ISAAC $T/soft_demo.py "$D/shape" "$D/prior.json" "$D" --scene $SCN ${SF_SOFT_ARGS:-}; SHEET="$D/shape"
elif [ $PHOTO = 1 ] && [ "$KIND" = book ]; then                                         # book / notebook lying open: leaves flipped one by one
  echo "== $(date +%T) [d2] one page and the whole book from the photo (SAM3 masks) -> page sheet, cover, spine (book_from_photo)"
  srvmask "$PROMPT page" page_mask.png; srvmask "$PROMPT" photo_mask.png
  $SF_PY $T/sheet_from_photo.py "$PIMG" "$D/sheet" --mask "$D/page_mask.png" $SZ2 ${SF_SHEET_ARGS:-}
  $SF_PY $T/book_from_photo.py "$PIMG" "$D/sheet" "$D/photo_mask.png" "$D/book"
  echo "== $(date +%T) [d4a] bend stiffness of a leaf calibrated in the simulator (strip of the same mesh spacing on a ridge)"
  for i in 1 2 3 4 5 6 7 8; do flock /tmp/sf_isaac.lock $SF_ISAAC $T/cloth_demo.py "$D/sheet" "$D/prior.json" "$D/calib" --calib 1 --seconds 4 | grep "\[cloth\] cantilever" || true
    $SF_PY $T/deform_prior.py --update "$D/prior.json" "$D/calib/cantilever.json" && break; done
  echo "== $(date +%T) [d4] Isaac Sim: the book, its leaves flipped one after another"; flock /tmp/sf_isaac.lock $SF_ISAAC $T/book_demo.py "$D/book" "$D/prior.json" "$D" ${SF_BOOK_ARGS:-}
else
  if [ $PHOTO = 1 ]; then echo "== $(date +%T) [d2] simulation sheet from the photo (SAM3 mask -> corners -> straightened texture; size: standard paper size, prior)"
    srvmask "$PROMPT" photo_mask.png; $SF_PY $T/sheet_from_photo.py "$PIMG" "$D/sheet" --mask "$D/photo_mask.png" $SZ2 ${SF_SHEET_ARGS:-}
  else echo "== $(date +%T) [d2] simulation sheet from the textured mesh"; $SF_PY $T/sheet_mesh.py "$WD/object_pbr.glb" "$D/sheet"
    echo "== $(date +%T) [d3] Gaussians bound to the sheet"; $GPY $T/gs_bind_sheet.py bind "$WD/gs_clean.ply" "$D/sheet/sheet.npz" "$D/binding.npz"; fi
  [ -n "${SF_MASS_KG:-}" ] && $SF_PY $T/deform_prior.py --area "$D/prior.json" "$D/sheet/sheet.npz"   # measured weight / the sheet's area -> g per m2
  THK=$($SF_PY -c "import json, sys; sys.path.insert(0, '$T'); import thick_render as TR; print(int(json.load(open('$D/prior.json'))['material'].get('thickness_m', 0) >= TR.THICK_MIN))")
  rm -f "$SHEET/loft.npz"
  if [ $PHOTO = 1 ] && [ $THK = 1 ]; then echo "== $(date +%T) [d2b] thick sheet: the AI shape of the same photo (Hunyuan3D 2.1, same mask) -> its thickness over the sheet (cells, seams, edges as the AI made them; size: the kind's loft)"
    ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $SF_SRV_PY_HY $ST/hunyuan_one.py photo.png photo_mask.png hy" | grep "hunyuan-one" ) 9>/tmp/sf_srv.lock
    mkdir -p "$D/hy"; rsync -a -e "ssh -p $PORT" $SRV:$SD/hy/ "$D/hy/"; $SF_PY $T/sheet_loft.py "$SHEET" "$D/hy/shape.glb" "$PIMG" "$D/photo_mask.png" "$D/prior.json"; fi
  QP=$($SF_PY -c "import json; print(json.load(open('$D/prior.json'))['material'].get('quilting', ''))")
  if [ -n "$QP" ] && [ ! -f "$SHEET/loft.npz" ]; then echo "== $(date +%T) [d2b] quilting cells measured on the straightened texture (pattern: VLM '$QP'; seams where the photo shows them)"
    $SF_PY $T/quilt_cells.py "$D/sheet" "$QP"; fi
  ENGS="surface"; [ "$($SF_PY -c "import json; print(json.load(open('$D/prior.json'))['material'].get('demo', '') in ('shake', 'cover'))")" = True ] && ENGS="surface pbd"   # moved through the air: PBD cloth (air drag)
  for ENG in $ENGS; do echo "== $(date +%T) [d4a] bend stiffness ($ENG) calibrated in the simulator: strip of the same mesh spacing until its bending length matches the kind's"
  for i in 1 2 3 4 5 6 7 8; do flock /tmp/sf_isaac.lock $SF_ISAAC $T/cloth_demo.py "$D/sheet" "$D/prior.json" "$D/calib" --calib 1 --seconds 4 --engine $ENG | grep "\[cloth\] cantilever" || true
    $SF_PY $T/deform_prior.py --update "$D/prior.json" "$D/calib/cantilever.json" && break; done; done
  echo "== $(date +%T) [d4] Isaac Sim cloth (surface deformable; shaken: PBD cloth with air) + demo"; CSCN=$($SF_PY -c "import json; d = json.load(open('$D/prior.json'))['material'].get('demo'); print(f'--scene {d}' if d else '')")   # the kind's usual handling (a comforter: shaken out)
  flock /tmp/sf_isaac.lock $SF_ISAAC $T/cloth_demo.py "$D/sheet" "$D/prior.json" "$D" $CSCN ${SF_CLOTH_ARGS:-}   # SF_CLOTH_ARGS="--scene shake": held by one edge and shaken
fi
echo "== $(date +%T) [d6] the simulation mesh along the same motion (grey, edges drawn)"; $SF_PY $T/sheet_traj_render.py "$SHEET" "$D/traj.npz" "$D/mesh_demo.mp4" --ffmpeg "$FF" --size 720
$FF -v error -y -i "$D/demo.mp4" -i "$D/mesh_demo.mp4" -filter_complex "[1:v][0:v]scale2ref=iw:ow/mdar[m][v];[v][m]vstack=inputs=2,format=yuv420p" -c:v libx264 -crf 20 "$FD/${NAME}_sim_and_mesh.mp4"
cp "$D/mesh_demo.mp4" "$FD/${NAME}_mesh_deform.mp4"
if [ $PHOTO = 1 ]; then $FF -v error -y -i "$D/demo.mp4" -vf format=yuv420p -c:v libx264 -crf 20 "$FD/${NAME}_cloth_demo.mp4"
else echo "== $(date +%T) [d5] Gaussians along the simulated motion"; $GPY $T/gs_bind_sheet.py render "$WD/gs_clean.ply" "$D/binding.npz" "$D/traj.npz" "$D/demo_gs.mp4"
$FF -v error -y -i "$D/demo.mp4" -i "$D/demo_gs.mp4" -filter_complex "[0:v][1:v]vstack=inputs=2,format=yuv420p" -c:v libx264 -crf 20 "$FD/${NAME}_cloth_demo.mp4"; fi
echo "== $(date +%T) done: $D/cloth.usda (Isaac asset), $FD/${NAME}_cloth_demo.mp4 (top: Isaac, textured sheet; bottom: the Gaussians on the same motion)"
