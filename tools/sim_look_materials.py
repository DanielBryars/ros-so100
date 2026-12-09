"""Fit a camera's response (gain per channel, gamma) from the colours of known things: block, printed parts, mat, bowl.

    <python> tools/sim_look_materials.py <repo_id> --look "<model terms only>" [--camera wrist_cam] [--episodes 9,19,...] [--stride 6]

For pose-matched frames (sim arm at the recorded state, block riding with the gripper as in sim_gap.py)
the sim's segmentation says which pixels are the block, the printed gripper parts, the mat and the bowl.
Each region, shrunk well inside its outline so that a few pixels of misregistration do not matter, gives
one colour in the sim render and one in the real frame. The response out = (gain_c * in) ** gamma + lift is
then fitted to those colour pairs (least squares, the black floor included), and the camera part of the look
spec is printed. Unlike sim_look_fit.py (whole-image tone) this weights the things the policy looks at, not the
dark background that fills most of a wrist frame.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from sim_gap import Scene  # noqa: E402
from sim_look import Look  # noqa: E402
from sim_replay import to_bgr  # noqa: E402

sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
from so100_expert.perception import Camera, Perception  # noqa: E402

GROUPS = {'block': ('duplo',), 'printed parts': ('gripper', 'moving_jaw'), 'mat': ('world',), 'bowl': ('bowl',)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('repo'); ap.add_argument('--look', default='headlight=0.3,0.0;shadows=0;arm=0.60,0.80,0.38')
    ap.add_argument('--camera', default='wrist_cam'); ap.add_argument('--episodes', default='9,19,29,39,0,5,14,26'); ap.add_argument('--stride', type=int, default=6)
    ap.add_argument('--shrink', type=int, default=15, help='px each region is eroded by'); ap.add_argument('--min-px', type=int, default=1500)
    ap.add_argument('--groups', default='block,printed parts,mat', help='regions used, of: block, printed parts, mat, bowl')
    ap.add_argument('--terms', default='gain,tint,gamma,lift', help='leave lift out to fit without a black level, gamma out for a straight gain')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo)
    ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
    per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
    look = Look(a.look); scene = Scene(look); m = scene.sim.model
    ids = {g: [i for i in range(m.nbody) if m.body(i).name in names] for g, names in GROUPS.items() if g in a.groups.split(',')}
    kernel = np.ones((2 * a.shrink + 1, 2 * a.shrink + 1), np.uint8)
    pairs = {g: [] for g in ids}; phase = {g: [] for g in ids}
    for e in [int(x) for x in a.episodes.split(',')]:
        idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]
        ov0 = to_bgr(ds[int(idx[0])]['observation.images.overhead_cam'])
        bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        scene.start(S, A, blk.xy, blk.yaw)
        for t in range(0, len(idx), a.stride):
            simf = scene.render(t)[a.camera].astype(np.float32); seg = scene.sim.bodies(a.camera)
            real = to_bgr(ds[int(idx[t])]['observation.images.' + a.camera])[:, :, ::-1].astype(np.float32)
            for g, bid in ids.items():
                mask = cv2.erode(np.isin(seg, bid).astype(np.uint8), kernel).astype(bool)
                if mask.sum() >= a.min_px:
                    pairs[g].append((np.median(simf[mask], 0), np.median(real[mask], 0)))
                    phase[g].append(0 if scene.tg is None or t < scene.tg else (1 if t < scene.tr else 2))
    X, Y, W = [], [], []
    print('%-14s %5s   sim colour (median RGB)   real colour' % ('region', 'n'))
    for g, p in pairs.items():
        if not p:
            print('%-14s %5d' % (g, 0)); continue
        s, r = np.array([x[0] for x in p]), np.array([x[1] for x in p])
        print('%-14s %5d   %-24s  %s' % (g, len(p), np.round(np.median(s, 0)).astype(int).tolist(), np.round(np.median(r, 0)).astype(int).tolist()))
        for ph, nm in enumerate(('before the grasp', 'block in the jaws', 'after the release')):
            k = np.array(phase[g]) == ph
            if k.sum() > 3:
                print('    %-18s %4d   %-24s  %s   (real, 90th percentile over frames: %s)' % (nm, k.sum(), np.round(np.median(s[k], 0)).astype(int).tolist(), np.round(np.median(r[k], 0)).astype(int).tolist(), np.round(np.percentile(r[k], 90, axis=0)).astype(int).tolist()))
        X.append(s); Y.append(r); W.append(np.full(len(p), 1.0 / len(p)))        # every region counts the same
    X, Y, W = np.concatenate(X) / 255.0, np.concatenate(Y) / 255.0, np.sqrt(np.concatenate(W))[:, None]

    def model(p, x):                      # as so100_sim/look.py applies them: gains, gamma, then the black level
        return np.clip((np.clip(x * p[:3], 0, None) ** p[3]) + p[4], 0, 1)

    best = None
    for g0, gam0, lift0 in ((0.7, 1.0, -0.2), (0.5, 1.0, 0.0), (1.0, 2.0, 0.0), (1.0, 1.0, -0.3), (0.8, 1.5, -0.1)):
        r = least_squares(lambda p: ((model(p, X) - Y) * W).ravel(), [g0, g0, g0, gam0 if 'gamma' in a.terms else 1.0, lift0 if 'lift' in a.terms else 0.0],
                          bounds=([0.05, 0.05, 0.05, 0.4 if 'gamma' in a.terms else 1 - 1e-9, -0.6 if 'lift' in a.terms else -1e-9], [6, 6, 6, 4.0 if 'gamma' in a.terms else 1 + 1e-9, 0.2 if 'lift' in a.terms else 1e-9]), x_scale=[1, 1, 1, 1, 0.1])
        if best is None or r.cost < best.cost:
            best = r
    p = best.x; g = p[:3]
    short = {'overhead_cam': 'overhead', 'wrist_cam': 'wrist'}[a.camera]
    spec = '%s.gain=%.3f;%s.tint=%.3f,1.0,%.3f' % (short, g[1], short, g[0] / g[1], g[2] / g[1]) + (';%s.gamma=%.3f' % (short, p[3]) if 'gamma' in a.terms else '') + (';%s.lift=%.4f' % (short, p[4]) if 'lift' in a.terms else '')
    print('mean abs error of the fitted response over %d colour pairs: %.1f of 255 (before: %.1f)' % (len(X), 255 * np.abs(model(p, X) - Y).mean(), 255 * np.abs(X - Y).mean()))
    for gname, pr in pairs.items():
        if pr:
            sm = np.median(np.array([x[0] for x in pr]), 0) / 255.0
            print('  %-14s sim %s -> fitted %s' % (gname, np.round(255 * sm).astype(int).tolist(), np.round(255 * model(p, sm[None])[0]).astype(int).tolist()))
    print('LOOK ' + spec)


if __name__ == '__main__':
    main()
