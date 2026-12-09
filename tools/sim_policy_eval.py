"""Closed-loop evaluation of a checkpoint in the MuJoCo scene, offline (no ROS, faster than real time).

    <python with mujoco + lerobot + torch> tools/sim_policy_eval.py <checkpoint> [--trials 20] [--look "<spec>"]
        [--home rest|expert|q1,..,q6] [--steps 450] [--max-velocity 0] [--max-lag 0] [--starts <repo_id>] [--at "x,y,yaw_deg;..."] [--sheet out.png]

Mirrors so100_lerobot/policy_node.py (30-tick ramp from the current pose, 0.05 rad per tick limit, the
checkpoint's own chunking) and scores like tools/policy_eval_sim.py (block centre inside the bowl rim,
z < 0.06 m). --max-velocity/--max-lag add the real driver's setpoint limits (dual_arm.launch.py). The
block starts at random in the expert's reset area, or with --starts where the overhead detector sees it
in the first frame of that dataset's episodes, or with --at at the places given. --look: bench, bench_dark, scene or a spec (so100_sim/look.py);
several may be given. Unlike the sim node this tool defaults to the plain scene and no driver limits: for
the sim node's defaults pass --look bench --max-velocity 1.5 --max-lag 0.2.
--droop, --jaw-offset, --jaw-give emulate three measured differences of the real arm that the scene does
not model (docs/experiments.md E17; sim_replay.Sim).
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'tools' / 'training'))
from sim_replay import Sim, CAMERAS, FPS, BOWL, BOWL_R, to_bgr  # noqa: E402
from sim_look import Look  # noqa: E402

HOMES = {'rest': [0.0, -1.6, 1.58, 1.2, 1.6, -0.17], 'expert': [0.0, -1.6, 0.2, 1.25, 0.0, 0.5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint'); ap.add_argument('--trials', type=int, default=20); ap.add_argument('--look', action='append')
    ap.add_argument('--home', default='rest'); ap.add_argument('--steps', type=int, default=450)
    ap.add_argument('--max-velocity', type=float, default=0.0); ap.add_argument('--max-lag', type=float, default=0.0)
    ap.add_argument('--starts', default=''); ap.add_argument('--area', default='0.17,0.30,-0.05,0.20'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--at', default='', help='block starts given outright, "x,y,yaw_deg;x,y,yaw_deg;..." (e.g. where it lay in trials on the real arm)')
    ap.add_argument('--sheet', default='', help='contact sheet of the first trials (overhead and wrist every 1.5 s)')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--jaw-offset', type=float, default=0.0, help="rad the real jaws stand wider than the model's at the same reading (sim_replay.Sim), e.g. 0.06")
    ap.add_argument('--jaw-give', type=float, default=0.0, help='rad the real jaws open further under the grasp (sim_replay.Sim), e.g. 0.115')
    ap.add_argument('--droop', default='', help='"<m per m>,<from reach m>": emulate the real arm standing lower than its joints read (sim_replay.Sim), e.g. 0.118,0.165')
    a = ap.parse_args()
    from act_io import load_act
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post = load_act(a.checkpoint, dev)
    home = np.array(HOMES[a.home] if a.home in HOMES else [float(v) for v in a.home.split(',')])
    rng = np.random.default_rng(a.seed)
    if a.at:
        starts = [(float(x), float(y), math.radians(float(w))) for x, y, w in (t.split(',') for t in a.at.split(';') if t.strip())]
    elif a.starts:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from so100_expert.perception import Perception, Camera
        per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
        ds = LeRobotDataset(a.starts); ep = np.array(ds.hf_dataset['episode_index']); starts = []
        for e in np.unique(ep)[:a.trials]:
            im = to_bgr(ds[int(np.where(ep == e)[0][0])]['observation.images.overhead_cam'])
            bowl = per.find_bowl(im); b = per.find_block(im, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
            if b is not None:
                starts.append((float(b.xy[0]), float(b.xy[1]), float(b.yaw)))
    else:
        x0, x1, y0, y1 = [float(v) for v in a.area.split(',')]
        starts = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi)) for _ in range(a.trials)]
    for spec in (a.look or ['']):
        look = Look(spec); sim = Sim(droop=tuple(float(v) for v in a.droop.split(',')) if a.droop else None, jaw_offset=a.jaw_offset, jaw_give=a.jaw_give); look.apply_model(sim.model)
        ok_n = 0; lifted_n = 0; touched_n = 0; strips = []
        for n, (bx, by, byaw) in enumerate(starts):
            sim.reset(home, [bx, by], byaw); policy.reset()
            last_cmd = sim.q; ramp_from = sim.q; drv = sim.q; maxz = 0.0; b0 = sim.block; frames = []
            for step in range(a.steps):
                im = {c: look.render(sim, c) for c in CAMERAS}
                obs = {'observation.state': torch.tensor(sim.q, dtype=torch.float32).unsqueeze(0), 'task': ['']}
                for c in CAMERAS:
                    obs['observation.images.' + c] = torch.from_numpy(im[c]).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
                with torch.no_grad():
                    target = post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy().astype(np.float64)
                cmd = ramp_from + (step + 1) / 30.0 * (target - ramp_from) if step < 30 else target
                cmd = last_cmd + np.clip(cmd - last_cmd, -0.05, 0.05); last_cmd = cmd
                if a.max_velocity > 0:
                    drv = drv + np.clip(cmd - drv, -a.max_velocity / FPS, a.max_velocity / FPS)
                else:
                    drv = cmd
                if a.max_lag > 0:
                    drv = np.clip(drv, sim.q - a.max_lag, sim.q + a.max_lag)
                sim.step(drv); maxz = max(maxz, sim.block[2])
                if a.sheet and n < 4 and step % 45 == 0:
                    frames.append(np.vstack([cv2.resize(im[c][:, :, ::-1], (240, 180)) for c in CAMERAS]))
            for _ in range(30):
                sim.step(drv)
            b1 = sim.block
            ok = bool(np.linalg.norm(b1[:2] - BOWL) < BOWL_R and b1[2] < 0.06); moved = float(np.linalg.norm(b1[:2] - b0[:2]))
            ok_n += ok; lifted_n += maxz > 0.03; touched_n += moved > 0.005 or maxz > 0.03
            if not a.quiet:
                print('trial %2d: block %.3f,%.3f -> %.3f,%.3f z %.3f  max z %.3f  moved %.3f  %s' % (n + 1, bx, by, b1[0], b1[1], b1[2], maxz, moved, 'SUCCESS' if ok else 'FAIL'), flush=True)
            if frames:
                strips.append(np.hstack(frames))
        if a.sheet and strips:
            cv2.imwrite(a.sheet.replace('.png', '_%s.png' % (look.name[:40] or 'scene')), np.vstack(strips))
        print('RESULT %d of %d in the bowl, %d lifted, %d touched   look: %s   driver cap %.1f rad/s lag %.2f' % (ok_n, len(starts), lifted_n, touched_n, spec or 'scene', a.max_velocity, a.max_lag), flush=True)


if __name__ == '__main__':
    main()
