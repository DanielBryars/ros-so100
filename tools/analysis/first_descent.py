"""Where the arm first comes down at the block, in the gripper's own frame, for the demonstrations and
for real trials of tools/policy_eval_places.sh. The measure of tools/analysis/closing_points.py, taken
at the lowest point of the first descent and not where the jaws come to rest, so that it does not
depend on how (or whether) a policy shuts the jaws: with averaged plans they often stop half shut on
the way up, and a closing "at rest" is then found late and high.

    python tools/analysis/first_descent.py out.csv <run dir> [<run dir> ...] [--policies T7,T10s1,T10s3]
        [--closings outputs/closing_points] [--repo danbhf/so100_real_teleop_v0_clean]

The first descent: after the fixed jaw's tip has risen 4 cm above the table on its way out, the lowest
point of its first dip below 3 cm (heights from the joint readings by the arm model).
Columns: run ('demos' or the run directory's name), place (episode for the demonstrations), policy,
success, face, t (s, the joint log's clock; for a demonstration from its start), took (a closing on the
block within 2 s of the descent, from <closings>/closings_real_<run>.csv; 1 for the demonstrations),
grip (gripper reading 1 s after), tip_x .. turn_deg as closing_points.measure(), from_mid (mm from the
middle of the demonstrations' first descents, in side and room).
"""
import argparse
import csv
import glob
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closing_points as C                                         # noqa: E402


def descent(q):
    """row of the lowest point of the first dip of the tip below 3 cm after it has been above 4 cm; None if there is none"""
    z = []
    for row in q:
        C.kin.set(row)
        z.append(C.kin.point()[2])
    z = np.array(z)
    if not (z > 0.04).any():
        return None
    i0 = int(np.argmax(z > 0.04))
    if not (z[i0:] < 0.03).any():
        return None
    i1 = i0 + int(np.argmax(z[i0:] < 0.03))
    i2 = i1 + int(np.argmax(z[i1:] > 0.04)) if (z[i1:] > 0.04).any() else len(z)
    return i1 + int(np.argmin(z[i1:i2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('runs', nargs='+'); ap.add_argument('--policies', default='')
    ap.add_argument('--closings', default='outputs/closing_points'); ap.add_argument('--repo', default='danbhf/so100_real_teleop_v0_clean')
    a = ap.parse_args()
    keep = set(a.policies.split(',')) if a.policies else None
    rows = []
    root = str(Path.home() / '.cache/huggingface/lerobot' / a.repo) + '/'
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'meta/episodes/**/*.parquet', recursive=True))])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'data/**/*.parquet', recursive=True))])
    cap = cv2.VideoCapture(root + 'videos/observation.images.overhead_cam/chunk-000/file-000.mp4')
    for i, k in enumerate(ep['dataset_from_index'].tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k) + 2)
        ok, img = cap.read()
        bowl = C.per.find_bowl(img)
        b = C.per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        S = np.stack(df[df['episode_index'] == i].sort_values('frame_index')['observation.state'].to_numpy())
        j = descent(S)
        if b is None or j is None:
            continue
        rows.append(dict(run='demos', place=i, policy='', success=1, t=round(j / 30.0, 2), took=1, grip=round(float(S[min(len(S) - 1, j + 30), 5]), 3), **C.measure(S[j], b.xy, b.yaw)))
    for d in a.runs:
        d = d.rstrip('/\\')
        run = os.path.basename(d)
        T = pd.read_csv(os.path.join(d, 'trials.csv'))
        cl = pd.read_csv(os.path.join(a.closings, 'closings_real_%s.csv' % run))
        for _, r in T.iterrows():
            f = os.path.join(d, 'p%d_%s_joints.csv' % (r.place, r.policy))
            if (keep and r.policy not in keep) or not os.path.exists(f) or pd.isna(r.block_x):
                continue
            L = list(csv.reader(open(f)))[1:]
            S = np.array([[float(v) for v in l[2:8]] + [float(l[0])] for l in L if l[1] == 'state' and l[2]])
            j = descent(S[:, :6])
            row = dict(run=run, place=r.place, policy=r.policy, success=r.success, face=r.get('face_up', ''))
            if j is not None:
                c = cl[(cl.place == r.place) & (cl.policy == r.policy) & (cl.hold != 'air')]
                row.update(t=round(float(S[j, 6]), 2), took=int(((c.t_close - S[j, 6]).abs() < 2.0).any()), grip=round(float(S[min(len(S) - 1, j + 30), 5]), 3),
                           **C.measure(S[j, :6], (r.block_x, r.block_y), math.radians(r.block_yaw_deg)))
            rows.append(row)
    M = pd.DataFrame(rows)
    D = M[M.run == 'demos']
    mid = (D.side_mm.median(), D.clear_mm.median())
    M['from_mid'] = np.hypot(M.side_mm - mid[0], M.clear_mm - mid[1]).round(1)
    M.to_csv(a.out, index=False)
    D = M[M.run == 'demos']
    print('wrote %s (%d rows)' % (a.out, len(M)))
    print('demonstrations: %d with a first descent; middle at side %.1f, room %.1f mm; from it median %.1f mm (90th %.1f, furthest %.1f); tip height %.1f (%.1f to %.1f)' % (
        len(D), mid[0], mid[1], D.from_mid.median(), D.from_mid.quantile(0.9), D.from_mid.max(), D.tip_z_mm.median(), D.tip_z_mm.min(), D.tip_z_mm.max()))
    for run in [r for r in M.run.unique() if r != 'demos']:
        g = M[M.run == run]
        h = g.dropna(subset=['from_mid'])
        print('%s: %d trials, %d with a first descent; took the block at it %d; from the demonstrations\' middle: median %.1f mm (took %.1f, did not %.1f); tip height median %.1f; |turn| median %.1f deg' % (
            run, len(g), len(h), h.took.sum(), h.from_mid.median(), h[h.took == 1].from_mid.median(), h[h.took == 0].from_mid.median(), h.tip_z_mm.median(), h.turn_deg.abs().median()))
        for pol in sorted(h.policy.unique()):
            k = h[h.policy == pol]
            print('     %-6s took at the first descent %d of %d, median %.1f mm from the middle; delivered %d' % (pol, k.took.sum(), len(k), k.from_mid.median(), g[g.policy == pol].success.sum()))
        print('   by distance from the middle: ' + ', '.join('%s mm: took %d of %d' % (lab, h[(h.from_mid >= lo) & (h.from_mid < hi)].took.sum(), ((h.from_mid >= lo) & (h.from_mid < hi)).sum())
                                                         for lab, lo, hi in (('under 15', 0, 15), ('15 to 30', 15, 30), ('30 to 45', 30, 45), ('over 45', 45, 1e9))))
        print('   delivered at the first descent %d, by a later try %d, not delivered %d' % (((g.success == 1) & (g.took == 1)).sum(), ((g.success == 1) & (g.took != 1)).sum(), (g.success == 0).sum()))


if __name__ == '__main__':
    main()
