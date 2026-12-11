"""Where the jaws close relative to the block: the real demonstrations, policy trials on the real arm, and
policy trials in the sim, all measured the same way with the same arm model.

    python tools/analysis/closing_points.py demos [--repo danbhf/so100_real_teleop_v0_clean] --out DIR
        -> DIR/closings_demos.csv
    python tools/analysis/closing_points.py real <run dir> --out DIR
        -> DIR/closings_real_<run dir name>.csv
        <run dir>: of tools/policy_eval_places.sh (trials.csv, p<place>_<policy>_joints.csv and _trial.mp4)
    python tools/analysis/closing_points.py sim <traj.npz> <name> --out DIR
        -> DIR/closings_sim_<name>.csv        <traj.npz>: tools/sim_policy_eval.py --traj

A closing: the gripper's reading has fallen at least 0.15 rad from where it last stood open and has come
to rest (less than 0.006 rad in 0.1 s), with the fixed jaw's tip below 6 cm and within 9 cm of the block.
What the jaws then hold is read from the gripper half a second later (hold()). On the real arm a hold also
needs the reading to stay above the command (HELD_GAP) and, for a hold by the thin side or a rim, the
block within reach of the jaws (REACH_MM); otherwise the closing counts as on nothing ('air').

Measured at the tick the jaws come to rest, in the gripper's own frame (the block's heading has a
half-turn ambiguity, the gripper's has none), against the block as it lay before the arm came:
  clear_mm  room between the fixed jaw and the block's near face, towards the moving jaw. 0: the block
            lies against the fixed jaw; more: the moving jaw sweeps it there; below 0: the fixed jaw comes
            down on the block
  side_mm   how far the block's middle lies to the side of the jaws (the block is 64 mm long)
  turn_deg  the jaws' opening against the block's short side (0: square across the 32 mm)
  tip_x, tip_y, jaw_heading_deg  the fixed jaw tip and the direction from it to the moving jaw, world frame
  tip_z_mm  the fixed jaw tip's height by the model (the real arm stands lower than the model, E17-E19:
            compare heights between demonstrations and trials, not with the block's 19 mm)
"The block as it lay before the arm came": demonstrations, the first frame of the episode; real trials,
the overhead film of the trial, the block as last seen a second or more before the jaws came to rest (the
arm hides it for the last 2 to 3 s); sim, the block 2 s before. The same model serves all three, so its
error against the real arm drops out between demonstrations and real trials.

Real trials: the film (10 frames a second) and the joint log are stopped together, so the film starts
before the log by the difference of their lengths (checked on 48 trials against the best match of
picture change and joint speed: within 0.13 s). A block sighting counts when it has the size the block
had at the start (15 %) and stands at the same place (3 mm) in a neighbouring frame: one frame alone can
be the arm. After a closing on nothing, the block as first seen again: how far the try moved it.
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'ros2_ws/src/so100_expert'))
from so100_expert.kinematics import Kinematics                     # noqa: E402
from so100_expert.perception import Camera, Perception             # noqa: E402

kin = Kinematics(REPO / 'scenes/so100_with_wrist_cam.xml')
per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
HALF_WIDTH_MM = 16.0
HELD_GAP = 0.045       # real arm: jaws that hold something rest this far (rad) above their command at some time in the half second after
                       # (across the block 0.28 to 0.34, by the thin side 0.12 to 0.14, a rim 0.05 to 0.06; on nothing: shut 0.03 to 0.04, half shut under 0.02)
REACH_MM = 50.0        # a hold by the thin side or a rim needs the block's middle this near the jaw tip (holds across the block: up to 47)


def closings(g):
    """indices at which the jaws have come to rest after closing, by the gripper's reading alone (30 a
    second). The command is not used: on the real arm it goes far below the reading when the jaws hold
    the block, in the sim it stays 0.2 rad under it (the driver's lag limit), so a threshold on the
    command that finds the real grasps misses the sim's."""
    out = []
    hi = g[0]
    for j in range(1, len(g) - 3):
        hi = max(hi, g[j])
        if hi - g[j] >= 0.15 and abs(g[j + 3] - g[j]) <= 0.006 and abs(g[j + 1] - g[j]) <= 0.006:
            out.append(j)
            hi = g[j]
    return out


def hold(g, j):
    """what the real jaws have between them half a second after they came to rest at sample j, from
    the gripper's reading (10 Dec 2026): 'block' 0.06 to 0.2 rad (across the 32 mm: 0.082 to 0.149),
    'thin' -0.06 to 0.06 (by the 19 mm side, or askew: about -0.02), 'rim' -0.14 to -0.06 (a block lying
    hollow side up pinched by one wall: -0.12 to -0.13), 'air' below -0.14 (shut on nothing: -0.144 to
    -0.153). '': a pause on the way, not a closing."""
    r = float(g[min(len(g) - 1, j + 15)])
    r0 = float(g[j])
    if abs(r - r0) > 0.05:
        return 'air' if r < -0.14 else ''
    return 'block' if 0.06 < r < 0.2 else 'thin' if -0.06 < r <= 0.06 else 'rim' if -0.14 <= r <= -0.06 else 'air' if r < -0.14 else ''


def hold_sim(g, block_z, j):
    """the same in the sim, where the block's height is known and the pads hold it at readings from 0.03
    to 0.65 (across, askew, by an end): 'block' if it is 15 mm up within 1.5 s of the jaws coming to
    rest, 'air' if not (shut on nothing, or stopped on the block without taking it), '' for a pause."""
    r = float(g[min(len(g) - 1, j + 15)])
    if block_z[min(len(g) - 1, j + 45)] > block_z[j] + 0.015 or block_z[j:min(len(g), j + 45)].max() > block_z[j] + 0.015:
        return 'block'
    return '' if abs(r - float(g[j])) > 0.05 and r >= -0.10 else 'air'


def measure(q, bxy, byaw):
    kin.set(q)
    tip = kin.point()
    h = kin.jaw_heading()                                   # from the fixed jaw towards the moving one
    e = np.asarray(bxy, float) - tip[:2]
    return dict(tip_x=round(float(tip[0]), 4), tip_y=round(float(tip[1]), 4), jaw_heading_deg=round(math.degrees(h), 1), tip_z_mm=round(1000 * float(tip[2]), 1),
                clear_mm=round(1000 * float(e[0] * math.cos(h) + e[1] * math.sin(h)) - HALF_WIDTH_MM, 1),
                side_mm=round(1000 * float(-e[0] * math.sin(h) + e[1] * math.cos(h)), 1),
                turn_deg=round((math.degrees(h - (byaw + math.pi / 2)) + 90) % 180 - 90, 1))


def at_block(q, bxy):
    kin.set(q)
    tip = kin.point()
    return tip[2] < 0.06 and np.linalg.norm(tip[:2] - np.asarray(bxy, float)) < 0.09


def write(path, rows, keys):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print('wrote %s (%d rows)' % (path, len(rows)))


def spread(name, v):
    return '%s median %.1f (10th to 90th %.1f to %.1f)' % (name, np.median(v), np.percentile(v, 10), np.percentile(v, 90))


# ---- demonstrations ---------------------------------------------------------------------------------
def demos(repo, out):
    import pandas as pd
    root = str(Path.home() / '.cache/huggingface/lerobot' / repo) + '/'
    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'meta/episodes/**/*.parquet', recursive=True))])
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + 'data/**/*.parquet', recursive=True))])
    cap = cv2.VideoCapture(root + 'videos/observation.images.overhead_cam/chunk-000/file-000.mp4')
    rows = []
    for i, k in enumerate(ep['dataset_from_index'].tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k) + 2)
        ok, img = cap.read()
        bowl = per.find_bowl(img)
        b = per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        st = np.stack(df[df['episode_index'] == i].sort_values('frame_index')['observation.state'].to_numpy())
        cl = [] if b is None else [j for j in closings(st[:, 5]) if hold(st[:, 5], j) and at_block(st[j], b.xy)]
        row = dict(episode=i, n_closings=len(cl))
        if cl:
            j = cl[0]
            row.update(block_x=round(float(b.xy[0]), 4), block_y=round(float(b.xy[1]), 4), t_close=round(j / 30.0, 2), hold=hold(st[:, 5], j),
                       grip_after=round(float(st[j, 5]), 3), **measure(st[j], b.xy, b.yaw))
        rows.append(row)
    write(os.path.join(out, 'closings_demos.csv'), rows, ['episode', 'n_closings', 'block_x', 'block_y', 't_close', 'hold', 'grip_after', 'tip_x', 'tip_y', 'jaw_heading_deg', 'tip_z_mm', 'clear_mm', 'side_mm', 'turn_deg'])
    R = [r for r in rows if 'clear_mm' in r]
    A = np.array([[r['side_mm'], r['clear_mm'], r['turn_deg'], r['tip_z_mm']] for r in R])
    mid = np.median(A[:, :2], 0)
    d = np.hypot(A[:, 0] - mid[0], A[:, 1] - mid[1])
    print('%d of %d demonstrations with a closing at the block; holds: %s' % (len(R), len(rows), {h: sum(r['hold'] == h for r in R) for h in sorted({r['hold'] for r in R})}))
    print('  ' + spread('room fixed jaw to block (mm)', A[:, 1]))
    print('  ' + spread('block to the side of the jaws (mm)', A[:, 0]))
    print('  ' + spread('jaws against the block\'s width (deg)', A[:, 2]))
    print('  ' + spread('tip height by the model (mm)', A[:, 3]) + ', highest %.1f' % A[:, 3].max())
    print('  the middle of the demonstrations: side %.1f, room %.1f mm; a demonstration lies %.1f mm from it (median; 90th %.1f, furthest %.1f)' % (mid[0], mid[1], np.median(d), np.percentile(d, 90), d.max()))


# ---- real trials ------------------------------------------------------------------------------------
def film_blocks(path):
    cap = cv2.VideoCapture(path)
    ok, img = cap.read()
    if not ok:
        return None
    bowl = per.find_bowl(img)
    blocks = []
    while ok:
        b = per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        blocks.append(None if b is None else (float(b.xy[0]), float(b.xy[1]), float(b.yaw), int(b.area_px), bool(b.upright)))
        ok, img = cap.read()
    return blocks


def real(d, out):
    d = d.rstrip('/\\')
    name = os.path.basename(d)
    T = {(r['place'], r['policy']): r for r in csv.DictReader(open(os.path.join(d, 'trials.csv')))}
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'p*_joints.csv')), key=lambda s: (int(os.path.basename(s)[1:].split('_')[0]), s)):
        place, pol = os.path.basename(f)[1:-len('_joints.csv')].split('_', 1)
        tr = T.get((place, pol))
        film = f[:-len('_joints.csv')] + '_trial.mp4'
        if tr is None or not tr['block_x'] or not os.path.exists(film):
            continue
        L = list(csv.reader(open(f)))[1:]
        S = np.array([[float(v) for v in l[2:8]] + [float(l[0])] for l in L if l[1] == 'state' and l[2]])
        K = np.array([[float(l[0]), float(l[7])] for l in L if l[1] != 'state' and l[2]]).reshape(-1, 2)       # time, gripper command
        blocks = film_blocks(film)
        if len(S) < 10 or not blocks:
            continue
        off = len(blocks) / 10.0 - S[-1, 6]                     # the film starts this long before the joint log
        a0 = np.median([b[3] for b in blocks[:5] if b]) if any(blocks[:5]) else None

        def size(b):
            return b is not None and a0 is not None and abs(b[3] - a0) < 0.15 * a0

        def same(a, b):
            return size(a) and size(b) and math.hypot(a[0] - b[0], a[1] - b[1]) < 0.003

        def seen(i):
            return 0 <= i < len(blocks) and ((i > 0 and same(blocks[i], blocks[i - 1])) or (i + 1 < len(blocks) and same(blocks[i], blocks[i + 1])))

        start = next((blocks[i] for i in range(10) if seen(i)), None)
        n = 0
        for j in closings(S[:, 5]):
            what = hold(S[:, 5], j)
            k = int(round((S[j, 6] + off) * 10))
            ib = next((i for i in range(min(k - 10, len(blocks) - 1), max(-1, k - 80), -1) if seen(i)), None)
            ref = blocks[ib] if ib is not None else start
            if not what or ref is None or not at_block(S[j, :6], ref[:2]):
                continue
            n += 1
            m = measure(S[j, :6], ref[:2], ref[2])
            if what in ('thin', 'rim') and math.hypot(m['clear_mm'] + HALF_WIDTH_MM, m['side_mm']) > REACH_MM:
                what = 'air'                                    # jaws not fully shut, but the block is not between them
            ic = np.searchsorted(K[:, 0], S[j:j + 16, 6], side='right') - 1 if len(K) else np.array([-1])
            if what != 'air' and (ic >= 0).all() and (S[j:j + 16, 5] - K[ic, 1]).max() < HELD_GAP:
                what = 'air'                                    # the jaws rest where they were told to: half shut on nothing (averaged plans do this)
            r = dict(run=name, place=place, policy=pol, face=tr.get('face_up', ''), success=tr['success'], closing=n, t_close=round(S[j, 6], 2), hold=what,
                     grip_after=round(float(S[j, 5]), 3), block_x=round(ref[0], 4), block_y=round(ref[1], 4), seen_s_before=round((k - ib) / 10.0, 1) if ib is not None else '',
                     moved_since_start_mm=round(1000 * math.hypot(ref[0] - start[0], ref[1] - start[1]), 1) if start else '', **m)
            if what == 'air':
                ia = next((i for i in range(k + 8, min(k + 70, len(blocks) - 1)) if seen(i) and seen(i + 1)), None)
                if ia is not None:
                    r.update(moved_by_try_mm=round(1000 * math.hypot(blocks[ia][0] - ref[0], blocks[ia][1] - ref[1]), 1), after_upright=int(blocks[ia][4]))
            rows.append(r)
    write(os.path.join(out, 'closings_real_%s.csv' % name), rows, ['run', 'place', 'policy', 'face', 'success', 'closing', 't_close', 'hold', 'grip_after', 'block_x', 'block_y', 'seen_s_before',
                                                                    'moved_since_start_mm', 'tip_x', 'tip_y', 'jaw_heading_deg', 'tip_z_mm', 'clear_mm', 'side_mm', 'turn_deg', 'moved_by_try_mm', 'after_upright'])
    for r in rows:
        print('p%-2s %-6s %-6s ok=%s closing %d at %5.1f s %-5s (%+.3f): room %+6.1f, to the side %+6.1f mm, turn %+5.1f deg, tip z %4.1f%s' % (
            r['place'], r['policy'], r['face'], r['success'], r['closing'], r['t_close'], r['hold'], r['grip_after'], r['clear_mm'], r['side_mm'], r['turn_deg'], r['tip_z_mm'],
            '; the try moved the block %.0f mm%s' % (r['moved_by_try_mm'], '' if r['after_upright'] else ', onto its side') if 'moved_by_try_mm' in r else ''))
    print('%d trials with a closing at the block of %d in trials.csv' % (len({(r['place'], r['policy']) for r in rows}), sum(1 for r in T.values() if r['block_x'])))


# ---- sim trials -------------------------------------------------------------------------------------
def sim(npz, name, out):
    Z = np.load(npz)
    rows = []
    for n, tr in enumerate(Z['traj']):                          # per tick: joints as read (6), command (6), block x y z yaw, pad midpoint (3)
        q, blk = tr[:, :6], tr[:, 12:16]
        k = 0
        for j in closings(q[:, 5]):
            what = hold_sim(q[:, 5], blk[:, 2], j)
            ref = blk[max(0, j - 60)]                           # 2 s before: about when the real arm last shows the block
            if not what or not at_block(q[j], ref[:2]):
                continue
            k += 1
            rows.append(dict(run=name, trial=n + 1, success=int(Z['success'][n]), closing=k, t_close=round(j / 30.0, 2), hold=what, grip_after=round(float(q[j, 5]), 3),
                             block_x=round(float(ref[0]), 4), block_y=round(float(ref[1]), 4), moved_in_2s_mm=round(1000 * float(np.linalg.norm(blk[j][:2] - ref[:2])), 1),
                             **measure(q[j], ref[:2], float(ref[3]))))
    write(os.path.join(out, 'closings_sim_%s.csv' % name), rows, ['run', 'trial', 'success', 'closing', 't_close', 'hold', 'grip_after', 'block_x', 'block_y', 'moved_in_2s_mm', 'tip_x', 'tip_y', 'jaw_heading_deg', 'tip_z_mm', 'clear_mm', 'side_mm', 'turn_deg'])
    print('%s: %d trials (%d in the bowl), %d closings at the block, %d on the block' % (name, len(Z['traj']), int(Z['success'].sum()), len(rows), sum(r['hold'] == 'block' for r in rows)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['demos', 'real', 'sim'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--repo', default='danbhf/so100_real_teleop_v0_clean')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.what == 'demos':
        demos(a.repo, a.out)
    elif a.what == 'real':
        real(a.args[0], a.out)
    else:
        sim(a.args[0], a.args[1], a.out)
