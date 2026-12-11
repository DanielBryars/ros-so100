#!/usr/bin/env python3
"""Make the files for replaying demonstrations on the real arm with tools/policy_eval_places.sh: the recorded
commands of one episode per place (p1.npy, p2.npy, ...) and the places themselves, the block's pose in each
episode's first frame.

  python tools/analysis/replay_set.py <out dir> [--repo danbhf/so100_real_teleop_v0_clean]
      [--episodes 3,17,40 | --near "x,y,yaw;x,y,yaw;..."]

--near: for each given place the demonstration whose block started nearest to it (the place replayed is
the demonstration's own, not the one given). Prints the places string for policy_eval_places.sh and
writes it to <out dir>/places.txt, with episodes.csv (place, episode, block x y yaw, frames).
Then, on the desktop:  WRIST_FILM=1 TOL_MM=15 tools/policy_eval_places.sh <tag> "$(cat <dir>/places.txt)" replay=replay:<dir>
"""
import argparse, csv, glob, math, os, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closing_points as C      # noqa: E402  (the arm model and the overhead camera's block detector)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out'); ap.add_argument('--repo', default='danbhf/so100_real_teleop_v0_clean')
    ap.add_argument('--episodes', default=''); ap.add_argument('--near', default='')
    a = ap.parse_args()
    root = str(Path.home() / '.cache/huggingface/lerobot' / a.repo) + '/'
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'meta/episodes/**/*.parquet', recursive=True))])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'data/**/*.parquet', recursive=True))])
    cap = cv2.VideoCapture(root + 'videos/observation.images.overhead_cam/chunk-000/file-000.mp4')
    blocks = {}
    for i, k in enumerate(ep['dataset_from_index'].tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k) + 2)
        ok, img = cap.read()
        bowl = C.per.find_bowl(img)
        b = C.per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        if b is not None:
            face = C.per.block_face(img, b)
            blocks[i] = (float(b.xy[0]), float(b.xy[1]), math.degrees(float(b.yaw)), face[0] if isinstance(face, tuple) else face)
    if a.episodes:
        chosen = [int(v) for v in a.episodes.split(',')]
    elif a.near:
        chosen = []
        for p in a.near.split(';'):
            x, y = [float(v) for v in p.split(',')[:2]]
            chosen.append(min((i for i in blocks if i not in chosen), key=lambda i: math.hypot(blocks[i][0] - x, blocks[i][1] - y)))
    else:
        chosen = sorted(blocks)
    os.makedirs(a.out, exist_ok=True)
    rows, places = [], []
    for n, i in enumerate(chosen, 1):
        g = df[df['episode_index'] == i].sort_values('frame_index')
        A = np.stack(g['action'].to_numpy()).astype(np.float64)
        np.save(os.path.join(a.out, 'p%d.npy' % n), A)
        x, y, yaw, face = blocks[i]
        rows.append(dict(place=n, episode=i, block_x=round(x, 4), block_y=round(y, 4), block_yaw_deg=round(yaw, 1), face=face, frames=len(A)))
        places.append('%.4f,%.4f,%.1f' % (x, y, yaw))
    with open(os.path.join(a.out, 'episodes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    open(os.path.join(a.out, 'places.txt'), 'w', newline='').write(';'.join(places))
    for r in rows:
        print(r)
    print(';'.join(places))


if __name__ == '__main__':
    main()
