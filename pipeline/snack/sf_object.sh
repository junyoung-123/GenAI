#!/usr/bin/env bash
# SimFoundry object pipeline (standalone, any object): phone capture -> metric AI mesh + AI Gaussians fitted to the real
# frames -> Isaac Sim asset (NuRec USDZ: Gaussians to render + collision mesh) and a PBR mesh.
#   usage: sf_object.sh <capture (ARCore Recorder dir / zip, or an ingested dir) | ONE photo (.jpg/.png)> <object name, e.g. laptop> <work dir>
#   one photo (no capture): SF_BACK_PHOTO=<photo> the same object turned over (its back; optional), SF_SIZE_MM="W,D,H" measured size in mm (0 = not measured) or SF_LONG_MM (a prior), SF_MASS_KG measured weight (else the VLM's):
#          a rigid Isaac asset (no Gaussians, no parts: those need the capture's views); stages 1, 3, 7, 9, 16, 14, 17
#   config: sf_config.sh next to this script (copy sf_config.example.sh), or SF_CONFIG=<file>: local / server environments
#   env (all optional): SF_FROM (first stage, default 1; 17 = deliverables only), SF_TO (last stage, default all), SF_STATES=0 (capture already cut to one object state: no state judgement), SF_CANDIDATES (AI mesh candidates, 5),
#          SF_HINT_SEGMENTS (links per moving part type, e.g. 'finger=2,thumb=3': overrides the VLM's answer, see README)
#   Nothing about the object is written here: what moves, how many, its links, the small parts on a face and all
#   physical priors are asked to the VLM with photos of the capture (marked as priors); everything else is measured.
# Each stage writes into <work dir>; GPU-heavy model stages run on the server one at a time, the rest locally.
set -euo pipefail
CAPIN=$1; PROMPT=$2; WD=$(realpath -m "$3"); mkdir -p "$WD"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); ROOT=$(cd "$HERE/.." && pwd); T=$(bash "$HERE/merge_tools.sh"); CONF=${SF_CONFIG:-$ROOT/sf_config.sh}
[ -f "$CONF" ] || { echo "no config: copy $ROOT/sf_config.example.sh to $CONF and fill it in"; exit 1; }; source "$CONF"
SF_PY_GSPLAT=${SF_PY_GSPLAT:-$SF_PY}                                               # a python env with gsplat (the Gaussians' 360 renders); add it to sf_config.sh
P=$SF_PY; PT=$SF_PY_TRELLIS; ISAAC=$SF_ISAAC; export SF_ISAAC_ROOT=$(dirname "$SF_ISAAC") SF_SIMFOUNDRY SF_TRELLIS
SRV=$SF_SERVER; PORT=$SF_PORT; SD=$SF_SRV_WORK/$(basename "$WD"); ST="\$HOME/$SF_SRV_TOOLS"; FROM=${SF_FROM:-1}   # ST: tools path as run on the server
SSH="ssh -p $PORT $SRV"; RS="rsync -aL -e 'ssh -p $PORT'"   # -L: an ingested capture is linked file by file
up()   { eval $RS "$@"; }                                                     # rsync helper
srv()  { ( flock 9; $SSH "export SF_SIMFOUNDRY=$SF_SRV_SIMFOUNDRY; cd ~/$SD && $*" ) 9>/tmp/sf_srv.lock; }                                               # run on the server in the work dir
TO=${SF_TO:-99}                                                                    # last stage to run (e.g. 13: stop before the Isaac stages to look at the renders)
stage(){ local n=$1; shift; if [ "$n" -ge "$FROM" ] && [ "$n" -le "$TO" ]; then echo "== [$n] $* ($(date +%H:%M:%S))"; echo "$n $(date +%s) $*" >> "$WD/timing.log"; return 0; else return 1; fi; }
SAMP=$PROMPT; [ -s "$WD/sam_prompt.txt" ] && SAMP=$(cat "$WD/sam_prompt.txt")   # what SAM3 is asked for: the name, or what the VLM saw (stage 3) when SAM3 does not know the name
ANCHOR_MM=1.0; BACK_MM=2.0                                                      # Gaussians kept within ANCHOR_MM of the fitted surface; the photo-baked backing BACK_MM inside (behind the deepest Gaussian)
CAP=$WD/cap; SPY=$SF_SRV_PY; SGS=$SF_SRV_PY_GS; SHY=$SF_SRV_PY_HY                 # server environments (paths on the server)
$SSH "mkdir -p ~/$SD/cap/frames_full ~/$SD/gs ~/$SF_SRV_TOOLS"; up $T/*.py $SRV:$SF_SRV_TOOLS/        # the server always runs this checkout's tools

PHOTO=0; case "${CAPIN,,}" in *.jpg|*.jpeg|*.png|*.webp|*.heic) PHOTO=1;; esac
if [ $PHOTO = 1 ]; then   # ONE photo instead of a capture (any object): no cameras and no Gaussians. The object's outline (SAM3), the AI shape from the photo
  # (Hunyuan3D), its size measured (SF_SIZE_MM="W,D,H" mm, 0 = not measured; else SF_LONG_MM, a prior), the photo projected on it (the unseen back takes
  # the same projection: marked), what moves and its weight (VLM, marked; SF_MASS_KG if measured), then a rigid Isaac asset with a demo and 360-degree turns
  PV="$WD/photoviews/000000.png"; BK=""; [ -n "${SF_BACK_PHOTO:-}" ] && BK="$WD/photoviews/back.png"; SH="$WD/shape"; I_="$WD/isaac_photo"; NAME=$(echo "$PROMPT" | tr ' A-Z' '_a-z'); FD="$WD/final"; mkdir -p "$WD/photoviews" "$FD"
  if stage 1 "one photo (no capture): no cameras and no Gaussians; outline, shape and size from the photo"; then
    $P -c "from PIL import Image, ImageOps; ImageOps.exif_transpose(Image.open('$CAPIN')).convert('RGB').save('$PV')"; up "$PV" $SRV:$SD/photo.png
    if [ -n "$BK" ]; then $P -c "from PIL import Image, ImageOps; ImageOps.exif_transpose(Image.open('${SF_BACK_PHOTO}')).convert('RGB').save('$BK')"; up "$BK" $SRV:$SD/back.png; fi; fi
  if stage 3 "SAM3 mask of the object in the photo (server)"; then $SSH "rm -f ~/$SD/photo_mask.png"; srv "$SPY $ST/mask_one_sam3.py photo.png photo_mask.png --prompt '$SAMP'" | tail -1 || true
    if ! $SSH "test -s ~/$SD/photo_mask.png"; then   # SAM3 does not know the name (a product name): the VLM says what it looks like, SAM3 is asked for that
      srv "$SPY $ST/sam_name_vlm.py '$PROMPT' photo.png" | tail -1 > "$WD/sam_prompt.txt"; SAMP=$(cat "$WD/sam_prompt.txt"); echo "   SAM3 found no '$PROMPT': asked for '$SAMP' (VLM, from the photo)"
      srv "$SPY $ST/mask_one_sam3.py photo.png photo_mask.png --prompt '$SAMP'" | tail -1; fi
    up $SRV:$SD/photo_mask.png "$WD/" || { echo "   no mask of the object"; exit 1; }
    $P $T/mask_close.py "$PV" "$WD/photo_mask.png" && up "$WD/photo_mask.png" $SRV:$SD/   # a part SAM3 left out (a printed bar at the edge): back in
    if [ -n "$BK" ]; then $SSH "rm -f ~/$SD/back_mask.png"; srv "$SPY $ST/mask_one_sam3.py back.png back_mask.png --prompt '$SAMP'" | tail -1 || true   # the back: the same name
      if ! $SSH "test -s ~/$SD/back_mask.png"; then   # the back looks different (plain foil, a label): the VLM says what it looks like there
        SAMB=$(srv "$SPY $ST/sam_name_vlm.py '$PROMPT' back.png" | tail -1); echo "   SAM3 found no '$SAMP' in the back photo: asked for '$SAMB' (VLM, from the back photo)"
        srv "$SPY $ST/mask_one_sam3.py back.png back_mask.png --prompt '$SAMB'" | tail -1 || true; fi
      up $SRV:$SD/back_mask.png "$WD/" && { $P $T/mask_close.py "$BK" "$WD/back_mask.png" && up "$WD/back_mask.png" $SRV:$SD/; } || { echo "   no mask of the object in the back photo: the back is not used"; }; fi; fi
  if stage 7 "AI shape: Hunyuan3D 2.1 from the photo, and its AI texture from the same photo (Hunyuan3D-Paint: where the photo does not see) (server)"; then
    mkdir -p "$WD/hy"; BH=2; BS=0
    for SEED in 0 1 2 3; do                        # an AI shape may have a through-hole (a printed figure taken for a gap): other seeds, the least kept
      srv "$SHY $ST/hunyuan_one.py photo.png photo_mask.png hy --seed $SEED && cp hy/shape.glb hy/shape_s$SEED.glb" | tail -1; up $SRV:$SD/hy/shape_s$SEED.glb "$WD/hy/"
      HO=$($P $T/shape_holes.py "$WD/hy/shape_s$SEED.glb" | tail -1); echo "   AI shape, seed $SEED: through-holes $HO of its outline"
      if awk "BEGIN{exit !($HO < $BH)}"; then BH=$HO; BS=$SEED; fi; awk "BEGIN{exit !($HO < 0.005)}" && break; done
    [ "$SEED" != "$BS" ] && { echo "   kept seed $BS"; $SSH "cp ~/$SD/hy/shape_s$BS.glb ~/$SD/hy/shape.glb"; }
    srv "$SHY $ST/hunyuan_paint.py hy" | grep "hunyuan-paint" || true; up $SRV:$SD/hy/ "$WD/hy/"
    srv "$SPY $ST/depth_one_da3.py photo.png photo_mask.png photo_depth.npz" | grep "da3-one"; up $SRV:$SD/photo_depth.npz "$WD/"; fi   # the photo's depth: the shape's front or back
  if stage 9 "size (measured W,D,H, else a prior); the photo's camera (outline + inner edges); texture: the photo where it sees, the AI texture elsewhere"; then
    if [ -n "${SF_SIZE_MM:-}" ]; then SZ="--size-mm $SF_SIZE_MM"; else SZ="--long-mm ${SF_LONG_MM:?one photo has no scale: give SF_SIZE_MM (measured W,D,H mm) or SF_LONG_MM (a prior)}"; fi
    if [ -z "${SF_SIZE_MM:-}" ]; then VD=${SF_VIEW_DEPTH_MM:-$(srv "$SPY $ST/vlm_view_depth.py '$PROMPT' $SF_LONG_MM photo.png $( [ -n "$BK" ] && echo back.png )" | tail -1)}   # depth along the line of sight: given (SF_VIEW_DEPTH_MM, e.g. from product pages), else a VLM prior
      echo "   along the camera's line of sight: $VD mm ($( [ -n "${SF_VIEW_DEPTH_MM:-}" ] && echo given || echo 'VLM, the photo(s)'))"; SZ="$SZ --view-depth-mm $VD"; fi
    $P $T/soft_shape.py "$WD/hy/shape.glb" "$PV" "$WD/photo_mask.png" "$SH" $SZ --paint "$WD/hy/shape_paint.glb" --depth "$WD/photo_depth.npz" \
      $( [ -n "$BK" ] && [ -s "$WD/back_mask.png" ] && echo "--back $BK --back-mask $WD/back_mask.png" ) | grep "soft-shape"
    $P - "$SH" "$WD" <<'EOF2'
import sys, numpy as np, trimesh; from PIL import Image; s, w = sys.argv[1], sys.argv[2]; S = np.load(f'{s}/shape.npz')   # textured mesh (glTF y up) + collision mesh
mt = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(f'{s}/shape_tex.png'), metallicFactor=0.0, roughnessFactor=0.5)
m = trimesh.Trimesh(S['V'], S['F'], visual=trimesh.visual.TextureVisuals(uv=S['UV'], material=mt), process=False); m.export(f'{w}/object_pbr.glb')
trimesh.Trimesh(S['V'], S['F'], process=False).export(f'{w}/collision.ply'); print(f'   mesh {np.round(m.extents * 1000).astype(int).tolist()} mm -> {w}/object_pbr.glb', flush=True)
EOF2
  fi
  if stage 11 "AI Gaussians: TRELLIS on the measured shape (its voxels), colours from the textured mesh (the photos where they see); floaters trimmed; NuRec USDZ with the collision mesh"; then
    rm -rf "$WD/variant"; mkdir -p "$WD/variant"
    $P - "$SH" "$PV" "$WD/photo_mask.png" "$WD/variant" <<'EOF2'
import sys, numpy as np, trimesh, cv2; s, pv, mk_, o = sys.argv[1:5]; S = np.load(f'{s}/shape.npz')   # the measured shape; the same shape in the AI's own frame
V, F = S['V'], S['F']; trimesh.Trimesh(V, F, process=False).export(f'{o}/shape_scene.glb')          # (TRELLIS was trained on it, as on Hunyuan's: the capture
trimesh.Trimesh((V @ np.linalg.inv(S['M_ai'])) + S['C0'], F, process=False).export(f'{o}/shape_ai.glb')   # path's stage 11 uses the same); the photo cut out
def cut(pv, mk_, out):
    im = cv2.imread(pv); mk = cv2.resize(cv2.imread(mk_, 0), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 127; ys, xs = np.nonzero(mk)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2; h = int(0.55 * max(np.ptp(xs), np.ptp(ys))) + 1   # square, 10% margin
    rgba = np.dstack([im, 255 * mk.astype(np.uint8)]); P_ = np.zeros((2 * h, 2 * h, 4), np.uint8)
    y0, x0 = cy - h, cx - h; sy, sx = slice(max(0, y0), min(im.shape[0], cy + h)), slice(max(0, x0), min(im.shape[1], cx + h))
    P_[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = rgba[sy, sx]; cv2.imwrite(out, cv2.resize(P_, (518, 518), interpolation=cv2.INTER_AREA))
cut(pv, mk_, f'{o}/photo_rgba.png')
EOF2
    (cd $T && ATTN_BACKEND=xformers $PT trellis_variant.py "$WD/variant" "$WD/variant/shape_scene.glb" "$WD/variant/shape_ai.glb" "$WD/variant/shape_scene.glb" "$WD/variant/photo_rgba.png") | grep "variant\]" || true
    [ -f "$WD/variant/variant_gs_internal.ply" ] || { echo "   TRELLIS Gaussians failed"; exit 1; }
    $P $T/gs_to_scene.py "$WD/variant" "$WD/gs_photo_raw.ply"; $P $T/gs_trim_to_mesh.py "$WD/variant/shape_scene.glb" "$WD/gs_photo_raw.ply" "$WD/gs_photo_trim.ply" --max-mm 2.0
    $P $T/gs_color_from_mesh.py "$SH/shape.npz" "$SH/shape_tex.png" "$WD/gs_photo_trim.ply" "$WD/gs_photo.ply"   # each photo where its camera saw (TRELLIS blends a back photo into the front)
    (cd $SF_3DGRUT && export PATH=$PWD/.venv/bin:$PATH && python $T/gs_to_usdz.py "$WD/gs_photo.ply" "$WD/gs.usdz" > /dev/null && \
     python -m threedgrut.export.scripts.add_mesh_to_usdz --input_usdz "$WD/gs.usdz" --output_usdz "$WD/object_gs.usdz" --mesh_ply "$WD/collision.ply" --set_collision --set_invisible > /dev/null) \
      && echo "   NuRec USDZ (Gaussians + collision mesh): $WD/object_gs.usdz" || echo "   NuRec USDZ export failed (the Gaussians are in $WD/gs_photo.ply)"; fi
  if stage 16 "what moves (VLM, the photo) and its weight (measured, else VLM)"; then
    mkdir -p "$WD/artic/photos"; $P - "$PV" "$WD/photo_mask.png" "$WD/artic/photos/000.jpg" <<'EOF2'
import sys, numpy as np, cv2; im = cv2.imread(sys.argv[1]); mk = cv2.imread(sys.argv[2], 0) > 127; ys, xs = np.nonzero(mk)   # the object with a margin (the photo may hold other things)
m_ = int(0.15 * max(np.ptp(xs), np.ptp(ys))); cv2.imwrite(sys.argv[3], im[max(0, ys.min() - m_):ys.max() + m_, max(0, xs.min() - m_):xs.max() + m_])
EOF2
    $SSH "mkdir -p ~/$SD/artic"; up "$WD/artic/photos" $SRV:$SD/artic/
    srv "$SPY $ST/object_profile.py '$PROMPT' artic/profile.json artic/photos/000.jpg" | tail -1; up $SRV:$SD/artic/profile.json "$WD/artic/"
    MOV=$($P -c "import json; d = json.load(open('$WD/artic/profile.json')); print(', '.join([m['name'] for m in d['moving']] + ([d['hinged_panel']] if d['hinged_panel'] else [])))")
    if [ -n "$MOV" ]; then echo "   moving parts (VLM): $MOV -- from one photo the parts and joints are not measured (needs a capture): built as ONE rigid body (marked)"; else echo "   rigid, no moving parts (VLM)"; fi
    srv "$SPY $ST/vlm_weight.py '$PROMPT' artic/mass.json artic/photos/000.jpg" | tail -1; up $SRV:$SD/artic/mass.json "$WD/artic/"   # weight and the base's share of it (VLM)
    if [ -n "${SF_MASS_KG:-}" ]; then $P -c "import json, sys; p = '$WD/artic/mass.json'; d = json.load(open(p)); d.update(mass_kg=float(sys.argv[1]), mass_source='measured: ' + sys.argv[2]); json.dump(d, open(p, 'w'), indent=1)" "$SF_MASS_KG" "${SF_MASS_SRC:-given}"; fi; fi
  if stage 14 "Isaac asset: rigid body (photo-textured mesh, convex-decomposition collision, mass) + demo (set down, pushed by a hand) + 360-degree turn"; then
    rm -f "$I_/rigid.json"; flock /tmp/sf_isaac.lock $ISAAC $T/photo_rigid.py "$SH" "$WD/artic/mass.json" "$I_" | grep "photo-rigid" || true
    [ -f "$I_/rigid.json" ] || { echo "   Isaac asset build failed (see the Isaac log)"; exit 1; }; fi
  if stage 17 "deliverables: mesh (y up, at the origin), 360-degree turns of the mesh and of the Isaac asset, the demo with the mesh below"; then
    FFM=$($P -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
    $P $T/export_final.py "$WD/object_pbr.glb" "$FD/${NAME}_mesh_final.glb"; $P $T/report/turntable.py "$FD/${NAME}_mesh_final.glb" "$FD/${NAME}_mesh" --frames 72 --ms 60
    $FFM -v error -y -i "$I_/turn360.mp4" -vf format=yuv420p -c:v libx264 -crf 20 "$FD/${NAME}_render_360.mp4"
    $P $T/sheet_traj_render.py "$SH" "$I_/traj.npz" "$I_/mesh_demo.mp4" --ffmpeg "$FFM" --size 720
    if [ -f "$WD/gs_photo.ply" ]; then cp "$WD/gs_photo.ply" "$FD/${NAME}_gaussians.ply"; [ -f "$WD/object_gs.usdz" ] && cp "$WD/object_gs.usdz" "$FD/${NAME}_gaussians.usdz"
      rm -rf "$WD/gs_turn"; $SF_PY_GSPLAT $T/gs_render_views.py "$WD/gs_photo.ply" "$WD/variant/shape_scene.glb" "$WD/gs_turn" --n 72 --res 720 --orbit 20 > /dev/null \
        && $FFM -v error -y -framerate 24 -i "$WD/gs_turn/w%03d.jpg" -c:v libx264 -crf 20 -pix_fmt yuv420p "$FD/${NAME}_gaussians_360.mp4"; fi
    $FFM -v error -y -i "$I_/demo.mp4" -i "$I_/mesh_demo.mp4" -filter_complex "[1:v][0:v]scale2ref=iw:ow/mdar[m][v];[v][m]vstack=inputs=2,format=yuv420p" -c:v libx264 -crf 20 "$FD/${NAME}_sim_and_mesh.mp4"
    ls "$FD"; fi
  echo "end $(date +%s)" >> "$WD/timing.log"; echo "== done ($(date +%H:%M:%S)), one photo: $I_/rigid.usda (Isaac), $WD/object_pbr.glb (mesh), $FD"; exit 0
fi
if stage 1 "ingest capture"; then
  if [ -f "$CAPIN/capture.json" ]; then mkdir -p "$CAP"                         # already ingested: link its files, keep our own selection
    for x in "$(realpath "$CAPIN")"/*; do case $(basename "$x") in frame_select*) ;; *) ln -sfn "$x" "$CAP/";; esac; done
  else $P $T/ingest_capture.py "$CAPIN" "$CAP"; fi; fi
KR=""; [ -f "$WD/keep_range.json" ] && KR="--keep-range $($P -c "import json; print(*json.load(open('$WD/keep_range.json'))['keep'])")"   # video cut to one object state (stage 8)
if stage 2 "frame selection, pass 1 (sharp, even directions; candidates)"; then $P $T/select_frames.py "$CAP" "$CAP/frame_select.json" $KR; fi
if stage 3 "SAM3 masks of the candidates (server)"; then
  $P - "$CAP" "$WD/cand.txt" <<'EOF'
import json, sys; c = sys.argv[1]; d = json.load(open(f'{c}/frame_select.json')); v2f = json.load(open(f'{c}/capture.json'))['video_frame_to_full']
open(sys.argv[2], 'w').write('\n'.join('%06d.jpg' % v2f[k] for k in sorted(set(d['usable']) | set(d['near']))))
EOF
  up "$CAP/capture.json" "$CAP/frame_select.json" "$CAP/odometry_full.csv" $SRV:$SD/cap/; up --files-from="$WD/cand.txt" "$CAP/frames_full/" $SRV:$SD/cap/frames_full/
  $SSH "rm -rf ~/$SD/masks_cand"; rm -rf "$WD/masks_cand"                          # no masks of an earlier run (e.g. before the video was cut)
  srv "$SPY $ST/masks_sam3.py cap odo masks_cand --prompt '$SAMP' --frames usable"; up $SRV:$SD/masks_cand "$WD/"
  FOUND=$($P -c "import glob, cv2; m = sorted(glob.glob('$WD/masks_cand/[0-9]*.png')); print(round(sum((cv2.imread(f, 0) > 127).any() for f in m) / max(len(m), 1), 3))")
  if $P -c "import sys; sys.exit(0 if $FOUND < 0.2 else 1)" && [ ! -s "$WD/sam_prompt.txt" ]; then   # a product name SAM3 does not know: the VLM names what it sees
    PH=$($P -c "import sys; f = [l.strip() for l in open('$WD/cand.txt') if l.strip()]; print(' '.join('cap/frames_full/' + f[int(i * (len(f) - 1) / 3)] for i in range(4)))")
    srv "$SPY $ST/sam_name_vlm.py '$PROMPT' $PH" | tail -1 > "$WD/sam_prompt.txt"; SAMP=$(cat "$WD/sam_prompt.txt"); echo "   SAM3 found '$PROMPT' in $FOUND of the frames: asked for '$SAMP' (VLM, from the photos)"
    $SSH "rm -rf ~/$SD/masks_cand"; rm -rf "$WD/masks_cand"; srv "$SPY $ST/masks_sam3.py cap odo masks_cand --prompt '$SAMP' --frames usable"; up $SRV:$SD/masks_cand "$WD/"; fi; fi
if stage 4 "frame selection, pass 2 (whole object in view)"; then $P $T/select_frames.py "$CAP" "$CAP/frame_select.json" --whole "$WD/masks_cand" --n 100 $KR; fi
if stage 5 "one metric camera set (ARCore + bundle adjustment)"; then rm -rf "$WD/cams"; $P $T/arcore_ba.py - "$CAP" "$WD/cams"; fi
if stage 6 "SAM3 masks of all used frames incl. close-ups (server)"; then
  up "$CAP/frame_select.json" $SRV:$SD/cap/; up "$WD/cams/cameras.npz" $SRV:$SD/cams.npz; $SSH "rm -rf ~/$SD/masks ~/$SD/masks_all ~/$SD/masks_text"; rm -rf "$WD/masks" "$WD/masks_all" "$WD/masks_other_state" "$WD/depth_da3"
  srv "$SPY $ST/masks_sam3.py cap cams.npz masks --prompt '$SAMP'"
  up $SRV:$SD/masks "$WD/"; mkdir -p "$WD/masks_all"; cp "$WD"/masks_cand/[0-9]*.png "$WD/masks_all/"; cp "$WD"/masks/[0-9]*.png "$WD/masks_all/"; fi   # the used frames' (completed) masks win over the candidate frames' ones
if stage 7 "AI mesh: Hunyuan3D 2.1 from the best whole-object frame (server)"; then
  up "$WD/masks_all" $SRV:$SD/; srv "$SHY $ST/gen_hunyuan.py cap cams.npz masks_all hy --candidates ${SF_CANDIDATES:-5}"; up $SRV:$SD/hy "$WD/"; fi
if stage 8 "placement of every AI shape candidate from the visual hull; frames of another object state left out; masks missing a part completed (server)"; then
  place_all() { best=""; bi=-1
    for c in "$WD"/hy/cand_*/; do k=$(basename "$c"); $P $T/place_init.py "$CAP" "$WD/cams/cameras.npz" "$WD/masks_all" "$c/shape.glb" "$WD/place_$k" --max-out 6 || continue
      i=$($P -c "import json; print(json.load(open('$WD/place_$k/place.json'))['iou'])"); echo "   $k IoU $i"
      if $P -c "import sys; sys.exit(0 if $i > $bi else 1)"; then bi=$i; best=$k; fi; done; }
  [ -d "$WD/masks_other_state" ] && mv "$WD"/masks_other_state/*.png "$WD/masks_all/" 2>/dev/null; rm -rf "$WD/masks_other_state"   # re-runs start from all frames
  place_all
  # a block of frames the best shape cannot explain = the object in another state (lid closed, moved ...): leave those frames out
  # (SF_STATES=0: the capture was cut to one state beforehand, nothing is judged)
  OTHER=""
  # judged on every frame's silhouette aligned to its mask by one 2D similarity: a drifted camera is not another state
  if [ "${SF_STATES:-1}" != 0 ]; then $P $T/frame_iou.py "$WD/place_$best/mesh_ar.glb" "$WD/cams/cameras.npz" "$WD/masks_all" "$WD/place_frames.json" && \
    $P $T/object_states.py "$WD/place_frames.json" "$WD/states.json"
    OTHER=$($P -c "import json; print(' '.join('%06d' % f for f in json.load(open('$WD/states.json'))['other_frames']))"); fi
  if [ -n "$OTHER" ]; then
    K0=$($P -c "import json; print(json.load(open('$WD/states.json'))['keep'][0])"); K1=$($P -c "import json; print(json.load(open('$WD/states.json'))['keep'][1])")
    mkdir -p "$WD/masks_other_state"; for m in "$WD"/masks_all/[0-9]*.png; do f=$((10#$(basename "$m" .png))); { [ $f -lt $K0 ] || [ $f -gt $K1 ]; } && mv "$m" "$WD/masks_other_state/"; done
    echo "   frames outside $K0..$K1 left out ($(ls "$WD/masks_other_state" | wc -l) masks): placement again"; place_all
    $P $T/frame_iou.py "$WD/place_$best/mesh_ar.glb" "$WD/cams/cameras.npz" "$WD/masks_all" "$WD/place_frames_trim.json" && \
      $P $T/object_states.py "$WD/place_frames_trim.json" "$WD/states_trim.json" --trim $K0 $K1   # frames of the object moving at the cut
    for f in $($P -c "import json; print(' '.join('%06d' % f for f in json.load(open('$WD/states_trim.json'))['other_frames']))"); do mv "$WD/masks_all/$f.png" "$WD/masks_other_state/" 2>/dev/null; done; fi
  if [ -n "$OTHER" ] && [ ! -f "$WD/keep_range.json" ]; then                          # the object changed state during the capture: cut the video to the kept state
    # judged again with the shape placed on the kept part (a poor first shape can split one state into many): that shape,
    # as placed (not placed again: frames of another state would pull it), projected into every frame; states again; the
    # judgement whose kept state the shape explains better is used
    mv "$WD"/masks_other_state/*.png "$WD/masks_all/" 2>/dev/null
    $P $T/frame_iou.py "$WD/place_$best/mesh_ar.glb" "$WD/cams/cameras.npz" "$WD/masks_all" "$WD/place_judge.json" && \
      $P $T/object_states.py "$WD/place_judge.json" "$WD/states_judge.json"
    $P - "$WD" <<'EOF2'
import json, os, sys; w = sys.argv[1]; s1, t1 = json.load(open(f'{w}/states.json')), json.load(open(f'{w}/states_trim.json'))
med = lambda st, k: max([s[3] for s in st['states'] if s[0] >= k[0] and s[1] <= k[1]] or [0])
keep, src = t1['keep'], 'first judgement'
if os.path.exists(f'{w}/states_judge.json'):
    s2 = json.load(open(f'{w}/states_judge.json'))
    n_ = lambda st, k: sum(s[2] for s in st['states'] if s[0] >= k[0] and s[1] <= k[1])   # frames kept
    m1, m2 = med(s1, s1['keep']), med(s2, s2['keep'])                              # a shorter cut part fits a little better by itself: within 0.02 the judgement keeping more frames wins
    if m2 > m1 + 0.02 or (m2 >= m1 - 0.02 and n_(s2, s2['keep']) > n_(s1, s1['keep'])) or (m2 > m1 and n_(s2, s2['keep']) >= n_(s1, s1['keep'])): keep, src, s1 = s2['keep'], 'judged again with the shape of the kept part', s2
json.dump(dict(keep=keep, states=s1['states'], source=src), open(f'{w}/keep_range.json', 'w')); print(f'   state judgement: {src}')
EOF2
    echo "   video cut to frames $($P -c "import json; print(*json.load(open('$WD/keep_range.json'))['keep'], sep='..')"): the pipeline runs again from stage 2 on that part only"
    SF_FROM=2 exec bash "$0" "$CAPIN" "$PROMPT" "$WD"; fi
  echo "   -> $best (IoU $bi)"; rm -rf "$WD/place"; cp -r "$WD/place_$best" "$WD/place"; echo "$best" > "$WD/place/candidate.txt"
  # masks that left out a whole part of the object (a tripod under a camera, a hand's base): completed against the placed shape
  $SSH "rm -rf ~/$SD/masks_fill ~/$SD/masks_fill_text"; up "$WD/masks_all/" $SRV:$SD/masks_fill/; up "$WD/place/mesh_ar.glb" $SRV:$SD/place_mesh.glb
  srv "$SPY $ST/masks_complete.py cap cams.npz masks_fill place_mesh.glb" | grep -v "kept$" | grep "mask-complete"; up $SRV:$SD/masks_fill/ "$WD/masks_all/"
  N_=$($P -c "import json; print(sum(1 for r in json.load(open('$WD/masks_all/complete.json')) if r.get('fixed')))")
  if [ "$N_" -gt 0 ]; then echo "   $N_ masks completed: placement again"; place_all; echo "   -> $best (IoU $bi)"; rm -rf "$WD/place"; cp -r "$WD/place_$best" "$WD/place"; echo "$best" > "$WD/place/candidate.txt"; fi; fi
if stage 9 "observation fit of the AI shape candidates (coarse + fine), the one that matches the photos best is kept"; then
  # every candidate placed within 0.05 IoU of the best is fitted fully; silhouettes alone cannot tell a fist with 4 fingers
  # from one with two fingers fused, so among the candidates within 0.01 final IoU the inner structure decides (detail_score)
  $P - "$WD" > "$WD/cand_fit.txt" <<'EOF2'
import json, glob, os, sys; w = sys.argv[1]; r = {os.path.basename(os.path.dirname(p))[6:]: json.load(open(p))['iou'] for p in glob.glob(f'{w}/place_cand_*/place.json')}
b = max(r.values()); print(' '.join(k for k, v in sorted(r.items(), key=lambda kv: -kv[1]) if v >= b - 0.05))
EOF2
  # relative depth of every camera frame (Depth Anything 3, server): silhouettes cannot see concave parts (a hinge crease, gaps)
  DFR=$($P -c "import numpy as np; print(','.join(str(int(f)) for f in np.load('$WD/cams/cameras.npz')['full_idx']))")
  if [ ! -f "$WD/depth_da3/done" ]; then
    srv "$SPY $ST/depth_da3.py cap masks_all depth_da3 --frames $DFR" | tail -1; mkdir -p "$WD/depth_da3"; up "$SRV:$SD/depth_da3/" "$WD/depth_da3/" && touch "$WD/depth_da3/done"; fi
  for k in $(cat "$WD/cand_fit.txt"); do F_="$WD/fit_$k"
    $P $T/fit_object.py "$CAP" "$WD/cams/cameras.npz" "$WD/masks_all" "$WD/place_$k/mesh_ar.glb" "$F_" --iters 1500
    EX=$($P -c "import json; print(','.join(map(str, json.load(open('$F_/bad_frames.json'))['bad_camera_frames'])))")
    $P $T/fit_refine.py "$CAP" "$F_/cameras_corrected.npz" "$WD/masks_all" "$F_/mesh_fit.glb" "${F_}_ref" --exclude "$EX" --iters 5000 --w-pose 5 --rbf-mm 3.5 --depth "$WD/depth_da3"
    $P $T/detail_score.py "$CAP" "${F_}_ref/cameras_corrected.npz" "$WD/masks_all" "${F_}_ref/mesh_fit.glb" | tee "${F_}_ref/detail.txt"; done
  best=$($P - "$WD" $(cat "$WD/cand_fit.txt") <<'EOF2'
import json, re, sys; w = sys.argv[1]; ks = sys.argv[2:]
iou = {k: json.load(open(f'{w}/fit_{k}_ref/fit_refine.json'))['iou'] for k in ks}; det = {k: float(re.search(r'F1 ([0-9.]+)', open(f'{w}/fit_{k}_ref/detail.txt').read()).group(1)) for k in ks}
top = max(iou.values()); near = [k for k in ks if iou[k] >= top - 0.01]; best = max(near, key=lambda k: det[k])
print(best); json.dump(dict(iou=iou, detail_f1=det, chosen=best), open(f'{w}/cand_choice.json', 'w'), indent=1)
EOF2
)
  echo "   -> $best ($(cat "$WD/cand_choice.json" | tr -d '\n '))"
  rm -rf "$WD/fit" "$WD/fit_refine" "$WD/place"; cp -r "$WD/fit_$best" "$WD/fit"; cp -r "$WD/fit_${best}_ref" "$WD/fit_refine"; cp -r "$WD/place_$best" "$WD/place"
  cp "$WD/fit/mesh_fit.glb" "$WD/fit/mesh_fit_coarse.glb"; cp "$WD/fit_refine/mesh_fit.glb" "$WD/fit_refine/cameras_corrected.npz" "$WD/fit_refine/bad_frames.json" "$WD/fit/"; cp "$WD/fit_refine/iou_refine_per_view.npy" "$WD/fit/iou_per_view.npy"   # frames the fine fit brought back count downstream
  if [ "$($P -c "import json; print(json.load(open('$WD/fit/fit.json'))['mode'])")" = parts ]; then   # a base and a panel on a hinge: the crease is unseen by silhouettes
    $P $T/hinge_from_fit.py "$WD/fit/mesh_fit_coarse.glb" "$WD/fit/hinge_plates.json"; cp "$WD/fit/mesh_fit.glb" "$WD/fit/mesh_fit_prehinge.glb"
    $P $T/hinge_rebuild.py "$WD/fit/mesh_fit_prehinge.glb" "$WD/fit/hinge_plates.json" "$WD/fit/cameras_corrected.npz" "$WD/masks_all" "$WD/fit/mesh_fit.glb" "$WD/fit/hinge_rebuilt.json"; fi
  cp "$WD/fit/mesh_fit.glb" "$WD/fit/mesh_fit_prefill.glb"                         # thin parts the AI shape lacks (a thumb tip), added back from the silhouettes
  $P $T/hull_fill.py "$WD/fit/mesh_fit_prefill.glb" "$WD/fit/cameras_corrected.npz" "$WD/masks_all" "$WD/fit_refine/iou_refine_per_view.npy" "$WD/fit/mesh_fit.glb" "$WD/fit/hull_fill.json"; fi
if stage 10 "training views (all frames, SAM3 masks, cameras re-bundled from the fitted ones)"; then rm -rf "$WD/views"   # the silhouette fit moves each camera on its own (frames then disagree by up to 10 px: blurred Gaussians)
  $P $T/cams_rebundle.py "$WD/cams" "$WD/fit/cameras_corrected.npz" "$WD/fit/mesh_fit.glb" "$WD/masks_all" "$WD/fit/cameras_app.npz"   # feature BA from the fitted cameras, kept if the outline still fits
  $P $T/make_views.py "$CAP" "$WD/fit/cameras_app.npz" "$WD/fit/mesh_fit.glb" "$WD/views" --masks "$WD/masks_all" --bad "$WD/fit/bad_frames.json" --dilate-px 2; fi
if stage 11 "AI Gaussians: TRELLIS on the fitted geometry"; then rm -rf "$WD/crops" "$WD/variant"; $P $T/make_crops.py "$CAP" "$WD/views" "$WD/crops"
  (cd $T && ATTN_BACKEND=xformers $PT trellis_variant.py "$WD/variant" "$WD/fit/mesh_fit.glb" "$WD/place/shape_dec.glb" "$WD/place/mesh_ar.glb" "$WD"/crops/*.png)
  $P $T/gs_to_scene.py "$WD/variant" "$WD/variant/variant_gs_ar.ply"; fi
if stage 12 "Gaussian fine-tune on the real frames (server): whole frames -> register close-ups -> all"; then
  $SSH "rm -rf ~/$SD/views"; eval $RS -L "$WD/views" $SRV:$SD/; up "$WD/variant/variant_gs_ar.ply" $SRV:$SD/views/; up "$WD/fit/mesh_fit.glb" $SRV:$SD/
  srv "$SGS $ST/object_gs.py . --views views --init-ply views/variant_gs_ar.ply --steps 30000 --target-psnr 24 --max-steps 60000 --whole-first 8000 --reg-at 15000,25000 --reg-tol 1.0 --split-px 3 --res 1.0 --densify 1 --grow 0.0004 --sh 3 --pose-opt 1 --plain 1 --expo 1 --lr-geo 1.0 --ho-refine 2000 --sharp 0.5 --save-views views_r --anchor mesh_fit.glb --anchor-mm $ANCHOR_MM --out gs/gs.ply"   # Gaussians held on the fitted surface
  srv "$SGS $ST/gs_despecular.py gs/gs.ply gs/gs_clean.ply"; up $SRV:$SD/gs/gs_clean.ply $SRV:$SD/gs/gs.ply "$WD/"
  cp "$WD/gs_clean.ply" "$WD/gs_clean_raw.ply"; $P $T/gs_trim_to_mesh.py "$WD/fit/mesh_fit.glb" "$WD/gs_clean_raw.ply" "$WD/gs_clean.ply" --max-mm 1.0   # floaters off the surface (no needle shortening: where the AI mesh is a few mm off, it holed the surface: foil look, -2 dB)
  mkdir -p "$WD/views_r"; up $SRV:$SD/views_r/views.npz "$WD/views_r/"; ln -sfn "$WD/views/images" "$WD/views_r/images"; ln -sfn "$WD/views/masks" "$WD/views_r/masks"; fi   # cameras refined by the Gaussians (close-ups registered)
if stage 13 "PBR mesh texture baked from the real frames"; then   # photos through the fitted cameras (Gaussian renders carry reflection smears and edge needles)
  rm -rf "$WD/photoviews"; IOUF="$WD/fit_refine/iou_refine_per_view.npy"; [ -f "$IOUF" ] || IOUF=""
  $P $T/photo_views.py "$WD/fit" "$CAP/frames_full" "$WD/masks_all" "$WD/photoviews" ${IOUF:+--iou "$IOUF"}
  $P $T/gs_bake_pbr.py "$WD/fit/mesh_fit.glb" "$WD/photoviews" "$WD/object_pbr.glb"; fi
if stage 14 "Isaac asset: NuRec USDZ (Gaussians + collision mesh)"; then
  $P $T/support_flatten.py "$WD/fit/mesh_fit.glb" "$WD/collision.ply"
  (cd $SF_3DGRUT && export PATH=$PWD/.venv/bin:$PATH && python $T/gs_to_usdz.py "$WD/gs_clean.ply" "$WD/gs.usdz" && \
   python -m threedgrut.export.scripts.add_mesh_to_usdz --input_usdz "$WD/gs.usdz" --output_usdz "$WD/object.usdz" --mesh_ply "$WD/collision.ply" --set_collision --set_invisible); fi
if stage 15 "Isaac Sim check: colour from real cameras + drop test"; then
  FR=$($P -c "import numpy as np; v = np.load('$WD/views/views.npz'); w = v['full_idx'][v['whole']]; print(','.join(str(int(f)) for f in w[::max(1, len(w) // 3)][:3]))")
  $ISAAC $T/isaac_check.py "$WD/object.usdz" "$WD/isaac" --cams "$WD/fit/cameras_corrected.npz" --frames "$FR" --mesh "$WD/collision.ply"; fi
if stage 16 "interactive asset: what moves (VLM, photos) -> parts (SAM3 + views) -> joints (measured) + priors (VLM, marked) -> Isaac asset (usd); motions: sf_demo.sh per object"; then
  mkdir -p "$WD/artic"; MODE=$($P -c "import json; print(json.load(open('$WD/fit/fit.json'))['mode'])")
  # what a robot can move on THIS object: one VLM question with photos of the capture (cached; every answer marked as a prior)
  if [ ! -s "$WD/artic/profile.json" ]; then
    rm -rf "$WD/artic/photos"; $P $T/vlm_crops.py "$CAP/frames_full" "$WD/masks_all" "$WD/views/views.npz" "$WD/artic/photos" --n 4
    $SSH "mkdir -p ~/$SD/artic"; up "$WD/artic/photos" $SRV:$SD/artic/
    srv "$SPY $ST/object_profile.py '$PROMPT' artic/profile.json artic/photos/*.jpg" && up $SRV:$SD/artic/profile.json "$WD/artic/"; fi
  PHOTOS=$(cd "$WD" && ls artic/photos/*.jpg | tr '\n' ' ')
  prof() { $P -c "import json, sys; d = json.load(open('$WD/artic/profile.json')); print(eval(sys.argv[1]))" "$1"; }
  HPANEL=$(prof "d['hinged_panel']"); NMOV=$(prof "len(d['moving'])")             # what moves decides the JOINTS only; the appearance steps below are the same for every object
  if [ "$MODE" = parts ] && [ -n "$HPANEL" ]; then KIND=hinge                     # a panel on a hinge (laptop, box with lid ...)
    HM="$WD/fit/mesh_fit.glb"; [ -f "$WD/fit/mesh_fit_coarse.glb" ] && HM="$WD/fit/mesh_fit_coarse.glb"   # planes from the plate model
    $P $T/hinge_from_fit.py "$HM" "$WD/artic/hinge.json"
    $P - "$WD" <<'EOF2'
import sys, numpy as np, trimesh; from scipy.spatial import cKDTree; w = sys.argv[1]    # parts added by the hull fill (stage 9): their panel side from the nearest vertex
wl = np.load(f'{w}/artic/hinge.npy'); V = trimesh.load(f'{w}/fit/mesh_fit.glb', force='mesh', process=False).vertices
if len(V) > len(wl): wl = np.r_[wl, wl[cKDTree(V[:len(wl)]).query(V[len(wl):])[1]]]; np.save(f'{w}/artic/hinge.npy', wl)
EOF2
    HT=0; if [ -f "$WD/fit/hinge_rebuilt.json" ]; then                               # pivot (closes onto the base without passing through it) and panel thickness from stage 9
      HT=$($P - "$WD" <<'EOF2'
import json, sys; w = sys.argv[1]; H = json.load(open(f'{w}/artic/hinge.json')); R = json.load(open(f'{w}/fit/hinge_rebuilt.json'))
H.update(hinge_point=R['hinge_point'], hinge_point_planes=H['hinge_point'], source='measured (fitted mesh); pivot: ' + R['pivot_source'], panel_thickness_mm=R['panel_thickness_mm'])
json.dump(H, open(f'{w}/artic/hinge.json', 'w'), indent=1); print(R['panel_thickness_mm'])
EOF2
); echo "   hinge pivot and panel thickness ${HT} mm from the hinge rebuild"; fi
    $P - "$WD" <<'EOF2'
import sys, numpy as np; w = sys.argv[1]; wl = np.load(f'{w}/artic/hinge.npy'); np.savez(f'{w}/artic/hinge_parts.npz', vertex_part=np.where(wl >= 0.5, 0, -1), names=np.array(['panel']))
EOF2
    BOD="$WD/artic/hinge_parts.npz"; JOINTS=$(prof "d['hinged_panel'] or 'hinged panel'")
  elif [ "$NMOV" -gt 0 ]; then KIND=parts                                         # jointed parts (fingers ...), found in many views
    PARTS=$(prof "','.join([m['name'] for m in d['moving']] + [d['base']])"); EXPECT=$(prof "sum(m['count'] for m in d['moving'])")
    # links per part type: one focused VLM question per type with close-up photos (unless given in SF_HINT_SEGMENTS)
    TYPES=$(prof "','.join(f\"{m['name']}={m['count']}\" for m in d['moving'])")
    if [ -n "${SF_HINT_SEGMENTS:-}" ]; then SEGS=$SF_HINT_SEGMENTS; echo "   links per part type: $SEGS (given at run time)"
    else [ -s "$WD/artic/segments_vlm.txt" ] || srv "$SPY $ST/segments_vlm.py '$PROMPT' '$TYPES' $PHOTOS" | tail -1 > "$WD/artic/segments_vlm.txt"   # one question per type and photo, majority
      SEGS=$(cat "$WD/artic/segments_vlm.txt"); echo "   links per part type (VLM, majority over the photos): $SEGS"; fi
    echo "   moving parts (VLM): $PARTS, $EXPECT in all"
    FR=$($P -c "import numpy as np; v = np.load('$WD/views/views.npz'); w = v['full_idx'][v['whole']]; print(' '.join('cap/frames_full/%06d.jpg' % int(f) for f in w[np.linspace(0, len(w) - 1, 30).astype(int)]))")
    srv "$SPY $ST/sam3_parts.py parts_views $FR --prompts '$PARTS'"; up $SRV:$SD/parts_views "$WD/"
    $P $T/parts_lift.py "$WD/fit/mesh_fit.glb" "$WD/fit/cameras_corrected.npz" "$WD/parts_views" "$WD/parts" --objmasks "$WD/masks_all" --split 0.12 --base "${PARTS##*,}" --expect "$EXPECT" --types "$TYPES"
    PT_=${PARTS%,*}                                                               # the moving part types (all but the base)
    grep -q '"prior:' "$WD/artic/prior.json" 2>/dev/null || { srv "$SPY $ST/articulation_prior.py artic/prior.json --category '$PROMPT' --parts '$PT_' --images $PHOTOS" && up $SRV:$SD/artic/prior.json "$WD/artic/"; }   # the joints of the parts
    $ISAAC $T/build_parts_articulated.py "$WD/collision.ply" "$WD/parts/parts.npz" "$WD/parts" "$WD/object.usdz" "$WD/artic/coarse"   # joints of the whole parts (no demo)
    rm -rf "$WD/partfield"; $SF_PY_PARTFIELD $T/partfield_feats.py "$WD/fit/mesh_fit.glb" "$WD/partfield"        # AI part features (PartField)
    $P $T/parts_phalanx.py "$WD/fit/mesh_fit.glb" "$WD/parts/parts.npz" "$WD/partfield/face_feats.npy" "$WD/artic/coarse/joints.json" "$WD/segments" --counts "$SEGS"
    BOD="$WD/segments/parts.npz"; JOINTS=""
  else KIND=rigid; echo "   rigid object without moving parts (VLM)"
    $P - "$WD" <<'EOF2'
import sys, numpy as np, trimesh; w = sys.argv[1]; n = len(trimesh.load(f'{w}/fit/mesh_fit.glb', force='mesh', process=False).vertices); np.savez(f'{w}/artic/body_parts.npz', vertex_part=-np.ones(n, int), names=np.array([], str))
EOF2
    BOD="$WD/artic/body_parts.npz"; JOINTS=""; fi
  # ---- appearance: the same steps for every object
  GD="$WD/artic/gs"; rm -rf "$GD" "$WD/artic/plates"; mkdir -p "$GD"
  $P $T/parts_gs_split.py "$WD/gs_clean.ply" "$WD/fit/mesh_fit.glb" "$BOD" "$GD/split"                                    # each Gaussian to its body (axes across a cut shortened)
  $P $T/flat_plates.py "$WD/fit/mesh_fit.glb" "$WD/views_r" "$BOD" "$GD/split" "$GD/plated" "$WD/artic/plates"           # flat faces as a reference only (where small pressable parts are looked for); the Gaussians stay
  cp "$GD/split/colours.json" "$GD/" 2>/dev/null || true
  for f in "$GD"/plated/gs_*.ply; do $P $T/gs_trim_to_mesh.py "$WD/fit/mesh_fit.glb" "$f" "$GD/$(basename "$f")" --max-mm 1.0; done   # per body: fuzz outside the fitted outline
  [ "$KIND" = hinge ] && $P $T/gs_cut_crease.py "$WD/artic/hinge.json" "$GD/gs_base.ply" "$GD/gs_base.ply" --also "$GD/gs_panel.ply" "$GD/gs_panel.ply"   # hinge: crease Gaussians would not turn with the panel
  # small pressable parts (keys, buttons) on the largest up-facing plate, if there is one: the same question for every object
  rm -rf "$WD/ortho" "$WD/parts_ortho" "$WD/artic/face.json"; mkdir -p "$WD/ortho"
  $P - "$WD" <<'EOF2'
import sys, json, shutil, numpy as np; w = sys.argv[1]; P = json.load(open(f'{w}/artic/plates/plates.json'))['plates']
up = [p for p in P if np.array(p['n']) @ [0, 1, 0] > 0.9 and p['body'] == 'base']                   # the fixed body's top face (AR world: y up)
if up:
    p = max(up, key=lambda q: q['area_cm2']); shutil.copy(p['texture'], f'{w}/ortho/ortho.png'); json.dump(dict(plate=p['i']), open(f'{w}/artic/face.json', 'w'))
    print(f"   up-facing plate {p['i']} ({p['area_cm2']} cm2): small parts are looked for on it")
else: print('   no up-facing plate: no small pressable parts')
EOF2
  LABS=""
  if [ -f "$WD/artic/face.json" ]; then
    $SSH "mkdir -p ~/$SD/ortho"; up "$WD/ortho/ortho.png" $SRV:$SD/ortho/
    [ -s "$WD/artic/face_parts.txt" ] || srv "$SPY $ST/face_parts_vlm.py ortho/ortho.png '$PROMPT'" | tail -1 > "$WD/artic/face_parts.txt"   # kinds of small items on the plate (VLM, plate image)
    FACE=$(cat "$WD/artic/face_parts.txt"); echo "   items on the plate (VLM): $FACE"
    if [ -n "$FACE" ]; then
      srv "$SPY $ST/sam3_parts.py parts_ortho ortho/ortho.png --prompts '$FACE'"; up $SRV:$SD/parts_ortho "$WD/"
      $P $T/parts_regularize.py "$WD/parts_ortho/ortho_parts.npz" "$WD/parts_ortho/reg.npz" --image "$WD/ortho/ortho.png"
      LABS=$($P -c "import numpy as np; print(','.join(sorted(set(str(x) for x in np.load('$WD/parts_ortho/reg.npz')['labels']))))"); fi; fi
  NEED=$(echo "$LABS,$JOINTS" | sed 's/^,//; s/,$//')                               # priors (VLM, marked) for every kind not asked yet
  MISS=$($P -c "import json, os, sys; p = '$WD/artic/prior.json'; d = json.load(open(p))['parts'] if os.path.exists(p) else {}; print(','.join(k for k in sys.argv[1].split(',') if k and k not in d))" "$NEED")
  if [ -n "$MISS" ]; then srv "$SPY $ST/articulation_prior.py artic/prior_more.json --category '$PROMPT' --parts '$MISS' --images $PHOTOS" && up $SRV:$SD/artic/prior_more.json "$WD/artic/"
    $P -c "import json, os; p = '$WD/artic/prior.json'; d = json.load(open(p)) if os.path.exists(p) else {'parts': {}}; m = json.load(open('$WD/artic/prior_more.json')); d['parts'].update(m['parts']); [d.setdefault(k, v) for k, v in m.items() if k != 'parts']; json.dump(d, open(p, 'w'), indent=1)"; fi
  if [ -f "$WD/artic/face.json" ] && [ -n "$LABS" ]; then                           # moving small parts: their Gaussians leave the fixed body (the part meshes show them)
    FB=$($P -c "import json; f = json.load(open('$WD/artic/face.json'))['plate']; print(next(q['body'] for q in json.load(open('$WD/artic/plates/plates.json'))['plates'] if q['i'] == f))")
    $P $T/keys_gs.py cut "$GD/gs_$FB.ply" "$WD/artic/plates/plates.json" "$WD/artic/face.json" "$WD/parts_ortho/reg.npz" "$WD/artic/prior.json" "$GD/gs_$FB.ply"; fi
  (cd "$SF_3DGRUT" && export PATH=$PWD/.venv/bin:$PATH && for f in "$GD"/gs_*.ply; do python $T/gs_to_usdz.py "$f" "${f%.ply}.usdz"; done)
  $P $T/gs_bake_backing.py "$WD/object_pbr.glb" "$WD/gs_clean.ply" "$WD/object_back.glb"   # backing coloured by the Gaussians in front of it (the photo bake on the AI mesh showed through as streaks and specks)
  FACEJ="$WD/artic/face.json"; [ -f "$FACEJ" ] || FACEJ=-; REG="$WD/parts_ortho/reg.npz"; [ -f "$REG" ] || REG=-
  FR=$($P -c "import numpy as np; v = np.load('$WD/views/views.npz'); w = v['full_idx'][v['whole']]; print(','.join(str(int(f)) for f in w[::max(1, len(w) // 4)][:4]))")
  if [ "$KIND" = hinge ]; then US="$WD/artic/isaac/articulated.usda"; rm -f "$US"   # Isaac exits 0 on a script error: no stale asset may stand in for a failed build
    $ISAAC $T/build_articulated.py "$WD/fit/mesh_fit.glb" "$WD/artic/hinge.json" "$WD/artic/plates/plates.json" "$FACEJ" "$REG" "$WD/artic/prior.json" "$GD/gs_base.usdz" "$GD/gs_panel.usdz" "$WD/artic/isaac" "$WD/object_back.glb" $BACK_MM
  elif [ "$KIND" = parts ]; then US="$WD/artic/articulated.usda"; rm -rf "$US" "$WD/artic/colour"
    $ISAAC $T/build_parts_articulated.py "$WD/collision.ply" "$WD/segments/parts.npz" "$GD" "$WD/object.usdz" "$WD/artic" --joints-hint "$WD/segments/joints_hint.json" --prior "$WD/artic/prior.json" --backing "$WD/object_back.glb" --backing-mm $BACK_MM --plates "$WD/artic/plates/plates.json" --face "$FACEJ" --reg "$REG"
  else US=""; fi
  if [ -n "$US" ]; then [ -f "$US" ] || { echo "   asset build failed (see the Isaac log)"; exit 1; }
    $ISAAC $T/artic_colour_check.py "$US" "$GD/gs_base.usdz" "$WD/fit/cameras_corrected.npz" "$CAP/frames_full" "$WD/masks_all" "$WD/artic/plates/plates.json" "$WD/artic/colour" --frames "$FR" --domes 1400,1800,2200 --face "$WD/artic/face.json"   # dome brightness: lit meshes (moving small parts) ~ the photos
  fi
fi
if stage 17 "deliverables: mesh at the origin (y up), 360-degree renders of the mesh and of the Isaac asset"; then
  NAME=$(echo "$PROMPT" | tr ' A-Z' '_a-z'); FD="$WD/final"; mkdir -p "$FD"
  $P $T/export_final.py "$WD/object_pbr.glb" "$FD/${NAME}_mesh_final.glb"
  $P $T/report/turntable.py "$FD/${NAME}_mesh_final.glb" "$FD/${NAME}_mesh"                 # 72 frames x 60 ms (one turn 4.3 s), same as below
  US="$WD/artic/isaac/articulated.usda"; [ -f "$US" ] || US="$WD/artic/articulated.usda"
  [ -f "$US" ] || { US="$WD/final/.scene.usda"; $P $T/report/wrap_asset.py "$WD/object.usdz" "$WD/collision.ply" "$US"; }   # rigid object (no moving parts): the Isaac asset as it is
  DOME=$($P -c "import json, os; p = '$WD/artic/colour/colour.json'; print(json.load(open(p))['best_dome'] if os.path.exists(p) else 2000)")
  FFM=$($P -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"); rm -f "$FD/${NAME}_render_360.gif"   # 1080 px H.264 (a GIF has 256 colours)
  PXMM=$($P -c "
import numpy as np, trimesh; V = np.load('$WD/views_r/views.npz'); c = trimesh.load('$WD/collision.ply').bounds.mean(0)
z = [(M[:3, :3] @ c + M[:3, 3])[2] / K[0, 0] for M, K in zip(V['viewmat'], V['K'])]; print(round(float(np.median(z)) * 1000, 3))")   # the photos' pixel on the object (mm)
  [ -f "$US" ] && $ISAAC $T/report/isaac_turntable.py "$US" "$WD/object.usdz" "$FD/${NAME}_render_360.mp4" --dome "$DOME" --pt 256 --ffmpeg "$FFM" --min-px-mm "$PXMM"   # no zoom past the capture
  ls "$FD"; fi
echo "end $(date +%s)" >> "$WD/timing.log"; echo "== done ($(date +%H:%M:%S)): $WD/object.usdz (Isaac), $WD/object_pbr.glb (PBR mesh), $WD/fit/fit.json (sizes), $WD/artic (interactive asset; motions: sf_demo.sh $WD '$PROMPT')"
