"""A photo of the empty bench from the overhead camera, built from recorded episodes, for sim_look's plate term.

    <python> tools/sim_plate.py <repo_id> [--out outputs/gap/plate_overhead.png] [--frames 400]

For frames sampled before the block is released, the sim arm is set to the recorded state and its
(dilated) arm and block silhouettes mark the pixels to ignore; the plate is the per-pixel median of
what is left. Pixels the arm always covers keep the plain median. Also prints the tone terms that make
the sim arm's pixels match the real arm's (colour quantiles inside the arm silhouette).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from sim_replay import to_bgr  # noqa: E402
from sim_gap import Scene  # noqa: E402
from sim_look import Look  # noqa: E402
from so100_expert.perception import Perception, Camera  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('repo'); ap.add_argument('--out', default=str(REPO / 'outputs/gap/plate_overhead.png'))
    ap.add_argument('--frames', type=int, default=400); ap.add_argument('--look', default='headlight=0.15,0.0')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo)
    ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
    per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
    scene = Scene(Look(a.look)); sim = scene.sim; m = sim.model
    arm = np.array([i for i in range(m.nbody) if m.body(i).name not in ('world', 'bowl', 'duplo')]); duplo = sim.duplo
    eps = np.unique(ep); per_ep = max(1, a.frames // len(eps))
    stack = []; valid = []; rq = []; sq = []; Q = np.linspace(2, 98, 25)
    for e in eps:
        idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]
        ov0 = to_bgr(ds[int(idx[0])]['observation.images.overhead_cam'])
        bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        if blk is None:
            continue
        scene.start(S, A, blk.xy, blk.yaw)
        last = scene.tr if scene.tr is not None else len(idx) - 1
        for t in np.linspace(0, max(1, last - 3), per_ep).round().astype(int):
            real = np.ascontiguousarray(to_bgr(ds[int(idx[t])]['observation.images.overhead_cam'])[:, :, ::-1])
            simrgb = scene.render(int(t))['overhead_cam']; b = sim.bodies('overhead_cam')
            am = np.isin(b, arm); fg = am | (b == duplo)
            stack.append(real); valid.append(~cv2.dilate(fg.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool))
            core = cv2.erode(am.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)      # well inside the silhouette on both sides
            if core.sum() > 500:
                rq.append(np.percentile(real[core], Q, axis=0)); sq.append(np.percentile(simrgb[core], Q, axis=0))
    stack = np.stack(stack); valid = np.stack(valid)
    plain = np.median(stack, axis=0)
    masked = np.ma.median(np.ma.array(stack, mask=np.repeat(~valid[..., None], 3, axis=3)), axis=0)
    seen = valid.sum(0) >= 5
    plate = np.where(seen[..., None], masked.filled(0), plain).round().astype(np.uint8)
    cv2.imwrite(a.out, plate[:, :, ::-1])
    print('plate from %d frames of %d episodes -> %s   (pixels never clear of the arm: %.1f %%)' % (len(stack), len(eps), a.out, 100 * (1 - seen.mean())))
    # tone for the arm pixels: sim quantiles -> real quantiles, per channel, as gain * x ** gamma (least squares in log space)
    rq, sq = np.mean(rq, 0) / 255.0, np.mean(sq, 0) / 255.0
    ok = (sq > 0.02).all(1) & (rq > 0.02).all(1)
    gam = []; gain = []
    for c in range(3):
        g, k = np.polyfit(np.log(sq[ok, c]), np.log(rq[ok, c]), 1); gam.append(g); gain.append(np.exp(k))
    gm = float(np.mean(gam)); gains = [float(np.exp(np.mean(np.log(rq[ok, c]) - gm * np.log(sq[ok, c])))) for c in range(3)]
    # sim_look applies gain and tint before gamma: out = (gain * tint * x) ** gamma  ->  gain_c' = gains_c ** (1 / gamma)
    lin = [g ** (1.0 / gm) for g in gains]
    print('arm pixels, median colour real %s  sim %s' % (np.round(255 * rq[12]), np.round(255 * sq[12])))
    print('ARM TONE overhead.gain=%.3f;overhead.tint=%.3f,1.0,%.3f;overhead.gamma=%.3f' % (lin[1], lin[0] / lin[1], lin[2] / lin[1], gm))


if __name__ == '__main__':
    main()
