"""Bring a metric phone capture into one layout for the pipeline:
  Stray Scanner (iPhone/ARKit): <dir>/rgb.mp4 + odometry.csv          (zip or folder)
  ARCore Recorder (Android):    <dir>/rgb/NNNNNN.jpg + odometry.csv
Writes into <out_dir>:
  video.mp4            every --step-th frame (30 fps -> 10 fps), H.264 crf 12, for SimFoundry (frame_{k+1:04d}.png = row k)
  odometry_video.csv   one row per video frame (Stray layout: camera-to-world, OpenCV axes, metres, fx fy cx cy)
  odometry_full.csv    all frames (sorted), and frames_full.txt = where each full-rate frame image is (for close-up detail)
  capture.json         source type, sizes, counts
Usage: ingest_capture.py <capture dir or .zip> <out_dir> [--step 3]"""
import os, sys, json, glob, zipfile, argparse, subprocess, shutil, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--step', type=int, default=3)
ap.add_argument('--range', default=None, help='first:last capture frame to use (e.g. a part where the object is in one state)'); a = ap.parse_args()
import imageio_ffmpeg; FF = imageio_ffmpeg.get_ffmpeg_exe()
os.makedirs(a.out, exist_ok=True); src = a.src
if src.endswith('.zip'):                                                   # untrusted archive: extract into its own folder
    dst = os.path.join(a.out, 'raw'); os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        for n in z.namelist():
            p = os.path.normpath(os.path.join(dst, n))
            if not p.startswith(os.path.abspath(dst)): raise SystemExit(f'unsafe path in zip: {n}')
        z.extractall(dst)
    src = os.path.dirname(glob.glob(f'{dst}/**/odometry.csv', recursive=True)[0])
kind = 'stray' if os.path.exists(f'{src}/rgb.mp4') else 'arcore' if os.path.isdir(f'{src}/rgb') else None
if kind is None: raise SystemExit(f'{src}: neither rgb.mp4 (Stray) nor rgb/ (ARCore) found')
lines = open(f'{src}/odometry.csv').read().strip().split('\n'); hdr = lines[0]
rows = {int(r.split(',')[1]): [x.strip() for x in r.split(',')] for r in lines[1:]}
if a.range:
    r0, r1 = (int(x) for x in a.range.split(':')); rows = {i: r for i, r in rows.items() if r0 <= i <= r1}
full_dir = os.path.join(a.out, 'frames_full'); os.makedirs(full_dir, exist_ok=True)
if kind == 'stray':                                                        # decode once, keep every frame as JPEG (close-ups use full rate)
    cap = cv2.VideoCapture(f'{src}/rgb.mp4'); i = 0
    while True:
        ok, img = cap.read()
        if not ok: break
        if i in rows: cv2.imwrite(f'{full_dir}/{i:06d}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        i += 1
else:
    for i in rows:
        p = f'{src}/rgb/{i:06d}.jpg'
        if os.path.exists(p) and not os.path.exists(f'{full_dir}/{i:06d}.jpg'): shutil.copy(p, f'{full_dir}/{i:06d}.jpg')
idx = sorted(i for i in rows if os.path.exists(f'{full_dir}/{i:06d}.jpg'))
with open(f'{a.out}/odometry_full.csv', 'w') as f:
    f.write(hdr + '\n'); [f.write(', '.join(rows[i]) + '\n') for i in idx]
vid = idx[::a.step]; lst = f'{a.out}/_concat.txt'
with open(lst, 'w') as f:
    for i in vid: f.write(f"file '{os.path.abspath(f'{full_dir}/{i:06d}.jpg')}'\nduration {a.step / 30:.6f}\n")
subprocess.run([FF, '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-vf', f'fps={30 // a.step}', '-c:v', 'libx264', '-crf', '12',
                '-preset', 'slow', '-pix_fmt', 'yuv420p', f'{a.out}/video.mp4'], check=True)
with open(f'{a.out}/odometry_video.csv', 'w') as f:
    f.write(hdr + '\n')
    for k, i in enumerate(vid): r = list(rows[i]); r[1] = f'{k:06d}'; f.write(', '.join(r) + '\n')
for extra in ('frame_meta.csv', 'info.json'):                             # per-frame exposure / light estimate, recorder info
    if os.path.exists(f'{src}/{extra}'): shutil.copy(f'{src}/{extra}', f'{a.out}/{extra}')
if os.path.isdir(f'{src}/depth'):                                          # ARCore depth (uint16 mm), same frame numbers as rgb
    os.makedirs(f'{a.out}/depth', exist_ok=True)
    for i in idx:
        q = f'{src}/depth/{i:06d}.bin'
        if os.path.exists(q) and not os.path.exists(f'{a.out}/depth/{i:06d}.bin'): shutil.copy(q, f'{a.out}/depth/{i:06d}.bin')
    if os.path.exists(f'{src}/depth/size.txt'): shutil.copy(f'{src}/depth/size.txt', f'{a.out}/depth/size.txt')
h, w = cv2.imread(f'{full_dir}/{idx[0]:06d}.jpg').shape[:2]
o = np.array([[float(x) for x in rows[i][2:5]] for i in idx]); path = float(np.linalg.norm(np.diff(o, axis=0), axis=1).sum())
info = {'source': os.path.abspath(a.src), 'kind': kind, 'image_size': [w, h], 'frames_full': len(idx), 'frames_video': len(vid), 'step': a.step,
        'video_frame_to_full': vid, 'range': a.range, 'depth': os.path.isdir(f'{a.out}/depth'), 'trajectory_length_m': round(path, 2)}
json.dump(info, open(f'{a.out}/capture.json', 'w'), indent=1)
print(f'[ingest] {kind}: {len(idx)} frames {w}x{h}, video {len(vid)} frames, path {path:.1f} m -> {a.out}')
