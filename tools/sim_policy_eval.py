"""Closed-loop evaluation of a checkpoint in the MuJoCo scene, offline (no ROS, faster than real time).

    <python with mujoco + lerobot + torch> tools/sim_policy_eval.py <checkpoint> [--trials 20] [--look "<spec>"]
        [--home rest|expert|q1,..,q6] [--steps 450] [--max-velocity 0] [--max-lag 0] [--starts <repo_id>] [--at "x,y,yaw_deg;..."] [--jitter mm,deg] [--heading deg] [--csv out.csv] [--traj out.npz] [--sheet out.png]
        [--n-action-steps 25 | --ensemble 0.01] [--coord-shift dx_mm,dy_mm]

Mirrors so100_lerobot/policy_node.py (30-tick ramp from the current pose, 0.05 rad per tick limit, the
checkpoint's own chunking) and scores like tools/policy_eval_sim.py (block centre inside the bowl rim,
z < 0.06 m). --max-velocity/--max-lag add the real driver's setpoint limits (dual_arm.launch.py). The
block starts at random in the expert's reset area, or with --starts where the overhead detector sees it
in the first frame of that dataset's episodes, or with --at at the places given; --jitter moves each
start by up to that many mm in x and y and degrees in heading (uniform, --seed); --heading lays every
block at that heading (0: long side along x), keeping the places. --csv: one row per trial. --traj: every
trial tick by tick (joints as read, command sent, block, midpoint of the jaw pads), for
tools/analysis/policy_grasp_attempts.py. --look: bench, bench_dark, scene or a spec (so100_sim/look.py);
several may be given. Unlike the sim node this tool defaults to the plain scene and no driver limits: for
the sim node's defaults pass --look bench --max-velocity 1.5 --max-lag 0.2.
--n-action-steps: actions carried out per look (default: the checkpoint's, for T7 the whole chunk of 100);
--picture-delay N: the policy is given the pictures of N ticks ago with the current joint state.
--ensemble: look at every tick and average the overlapping plans with this coefficient (ACT's temporal
ensembling, 0.01 in the paper).
A checkpoint trained with the coordinate token (train_act.py --coord) is given the block's start, as the
simulator has it; --coord-shift moves the place it is told by that many mm in x and y, the block staying
where it is: does the policy go by the coordinate or by the pictures?
--friction "mat,pads": multiply the scene's sliding friction of the block on the mat (0.5) and of the block in
the jaws (2) by these factors, to see how much a result hangs on values that were never measured on the bench.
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
    ap.add_argument('--jitter', default='', help='"mm,deg": move every start by up to this much (uniform)'); ap.add_argument('--csv', default='')
    ap.add_argument('--heading', default='', help='deg: lay every block at this heading, keeping the places')
    ap.add_argument('--n-action-steps', type=int, default=0, help="actions carried out per look (0: the checkpoint's)")
    ap.add_argument('--first-action-steps', type=int, default=0, help='actions carried out from the first plan (0: as --n-action-steps); as the policy node')
    ap.add_argument('--ensemble', type=float, default=0.0, help='look at every tick and average the overlapping plans with this coefficient (0: off)')
    ap.add_argument('--picture-delay', type=int, default=0, help='ticks by which the pictures given to the policy are old (the joint state stays current), as cameras and transport make them')
    ap.add_argument('--traj', default='', help='npz: per trial and tick, the joints as read (6), the command sent (6), the block (x, y, z, yaw) and the midpoint of the two jaw pads (x, y, z)')
    ap.add_argument('--at', default='', help='block starts given outright, "x,y,yaw_deg;x,y,yaw_deg;..." (e.g. where it lay in trials on the real arm)')
    ap.add_argument('--sheet', default='', help='contact sheet of the first trials (overhead and wrist every 1.5 s)')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--jaw-offset', type=float, default=0.0, help="rad the real jaws stand wider than the model's at the same reading (sim_replay.Sim), e.g. 0.06")
    ap.add_argument('--jaw-give', type=float, default=0.0, help='rad the real jaws open further under the grasp (sim_replay.Sim), e.g. 0.115')
    ap.add_argument('--coord-shift', default='', help='"dx_mm,dy_mm": the place given to a checkpoint with the coordinate token is this far from where the block lies')
    ap.add_argument('--friction', default='', help='"mat,pads": factors on the sliding friction of the block on the mat and of the block in the jaws')
    ap.add_argument('--droop', default='', help='"<m per m>,<from reach m>": emulate the real arm standing lower than its joints read (sim_replay.Sim), e.g. 0.118,0.165')
    a = ap.parse_args()
    from act_io import COORD_KEY, coord_obs, load_act, load_metadata
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    overrides = {'n_action_steps': 1, 'temporal_ensemble_coeff': a.ensemble} if a.ensemble > 0 else ({'n_action_steps': a.n_action_steps} if a.n_action_steps > 0 else None)
    policy, pre, post = load_act(a.checkpoint, dev, overrides)
    look_every = int(policy.config.n_action_steps); meta = load_metadata(a.checkpoint)
    cshift = [float(v) / 1000 for v in a.coord_shift.split(',')] if a.coord_shift else [0.0, 0.0]
    if a.coord_shift and not meta.get('coord'):
        sys.exit('--coord-shift: this checkpoint takes no coordinate')
    looks = ('ensemble %.3g' % a.ensemble if a.ensemble > 0 else 'look every %d' % look_every) + (' (first plan %d)' % a.first_action_steps if a.first_action_steps else '') + (', pictures %d ticks old' % a.picture_delay if a.picture_delay else '') + (', friction x %s' % a.friction if a.friction else '') + (
        ", told the block's start" + (' shifted by %s mm' % a.coord_shift if a.coord_shift else '') if meta.get('coord') else '')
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
    if a.heading:
        starts = [(x, y, math.radians(float(a.heading))) for x, y, _ in starts]
    if a.jitter:
        jm, jd = (float(v) for v in a.jitter.split(',')); jr = np.random.default_rng(a.seed + 1)
        starts = [(x + jr.uniform(-jm, jm) / 1000, y + jr.uniform(-jm, jm) / 1000, w + math.radians(jr.uniform(-jd, jd))) for x, y, w in starts]
    for spec in (a.look or ['']):
        look = Look(spec); sim = Sim(droop=tuple(float(v) for v in a.droop.split(',')) if a.droop else None, jaw_offset=a.jaw_offset, jaw_give=a.jaw_give); look.apply_model(sim.model)
        if a.friction:
            fm, fp = (float(v) for v in a.friction.split(',')); m = sim.model; floor = m.geom('floor').id
            blk = {g for g in range(m.ngeom) if m.geom(g).name == 'duplo_body' or m.geom(g).name.startswith('stud_')}
            for i in range(m.npair):          # block on the mat: the scene's explicit contact pairs
                if floor in (m.pair_geom1[i], m.pair_geom2[i]) and {int(m.pair_geom1[i]), int(m.pair_geom2[i])} & blk:
                    m.pair_friction[i, :2] *= fm
            for g in blk | {m.geom('fixed_pad').id, m.geom('moving_pad').id}:          # block in the jaws: the larger of the two geoms' values
                m.geom_friction[g, 0] *= fp
        ok_n = 0; lifted_n = 0; touched_n = 0; strips = []; rows = []; trajs = []
        pads = [sim.model.geom(n).id for n in ('fixed_pad', 'moving_pad')]
        for n, (bx, by, byaw) in enumerate(starts):
            sim.reset(home, [bx, by], byaw)
            if a.first_action_steps > 0 and a.ensemble <= 0:      # the queue is made at reset and must hold the longer of the two
                policy.config.n_action_steps = max(a.first_action_steps, look_every); policy.reset(); policy.config.n_action_steps = a.first_action_steps
            else:
                policy.reset()
            last_cmd = sim.q; ramp_from = sim.q; drv = sim.q; maxz = 0.0; b0 = sim.block; frames = []; tr = []; past = []
            coord = coord_obs(meta, bx + cshift[0], by + cshift[1])
            for step in range(a.steps):
                im = {c: look.render(sim, c) for c in CAMERAS}
                if a.picture_delay > 0:
                    past.append(im); im = past[0]; del past[:max(0, len(past) - a.picture_delay)]
                obs = {'observation.state': torch.tensor(sim.q, dtype=torch.float32).unsqueeze(0), 'task': ['']}
                for c in CAMERAS:
                    obs['observation.images.' + c] = torch.from_numpy(im[c]).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
                if coord is not None:
                    obs[COORD_KEY] = coord
                with torch.no_grad():
                    target = post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy().astype(np.float64)
                if step == 0 and a.first_action_steps > 0 and a.ensemble <= 0: policy.config.n_action_steps = look_every
                cmd = ramp_from + (step + 1) / 30.0 * (target - ramp_from) if step < 30 else target
                cmd = last_cmd + np.clip(cmd - last_cmd, -0.05, 0.05); last_cmd = cmd
                if a.max_velocity > 0:
                    drv = drv + np.clip(cmd - drv, -a.max_velocity / FPS, a.max_velocity / FPS)
                else:
                    drv = cmd
                if a.max_lag > 0:
                    drv = np.clip(drv, sim.q - a.max_lag, sim.q + a.max_lag)
                sim.step(drv); maxz = max(maxz, sim.block[2])
                if a.traj:
                    tr.append(np.concatenate([sim.q, drv, sim.block, [sim.block_yaw()], sim.data.geom_xpos[pads].mean(0)]))
                if a.sheet and n < 4 and step % 45 == 0:
                    frames.append(np.vstack([cv2.resize(im[c][:, :, ::-1], (240, 180)) for c in CAMERAS]))
            for _ in range(30):
                sim.step(drv)
            b1 = sim.block
            ok = bool(np.linalg.norm(b1[:2] - BOWL) < BOWL_R and b1[2] < 0.06); moved = float(np.linalg.norm(b1[:2] - b0[:2]))
            ok_n += ok; lifted_n += maxz > 0.03; touched_n += moved > 0.005 or maxz > 0.03
            rows.append([n + 1, round(bx, 4), round(by, 4), round(math.degrees(byaw), 1), round(b1[0], 4), round(b1[1], 4), round(b1[2], 4), round(maxz, 4), round(moved, 4), int(ok)])
            if not a.quiet:
                print('trial %2d: block %.3f,%.3f yaw %4.0f -> %.3f,%.3f z %.3f  max z %.3f  moved %.3f  %s' % (n + 1, bx, by, math.degrees(byaw), b1[0], b1[1], b1[2], maxz, moved, 'SUCCESS' if ok else 'FAIL'), flush=True)
            if frames:
                strips.append(np.hstack(frames))
            trajs.append(tr)
        if a.sheet and strips:
            cv2.imwrite(a.sheet.replace('.png', '_%s.png' % (look.name[:40] or 'scene')), np.vstack(strips))
        if a.traj:
            np.savez_compressed(a.traj if len(a.look or ['']) == 1 else a.traj.replace('.npz', '_%s.npz' % (look.name[:40] or 'scene')),
                                traj=np.array(trajs, np.float32), starts=np.array(starts), success=np.array([r[-1] for r in rows]))
        if a.csv:
            import csv
            name = a.csv if len(a.look or ['']) == 1 else a.csv.replace('.csv', '_%s.csv' % (look.name[:40] or 'scene'))
            with open(name, 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['trial', 'x0', 'y0', 'yaw_deg', 'x1', 'y1', 'z1', 'max_z', 'moved', 'success']); w.writerows(rows)
        print('RESULT %d of %d in the bowl, %d lifted, %d touched   look: %s   driver cap %.1f rad/s lag %.2f   %s' % (ok_n, len(starts), lifted_n, touched_n, spec or 'scene', a.max_velocity, a.max_lag, looks), flush=True)


if __name__ == '__main__':
    main()
