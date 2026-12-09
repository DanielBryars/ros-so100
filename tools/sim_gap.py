"""How far do the sim's images move a policy trained on real data? Pose-matched real/sim frame pairs.

    <python with mujoco + lerobot + torch> tools/sim_gap.py <repo_id> <checkpoint> [--episodes 9,19,29,39] [--stride 6]
        [--look "<spec>"] [--out outputs/gap/<name>] [--sheet-episodes 2]

For sampled frames of recorded real episodes the sim arm is set to the recorded joint state (no
physics) and both cameras are rendered; the block starts where the overhead detector sees it in the
episode's first frame, rides with the gripper from the frame the real gripper closes on it and is
left in the bowl when it opens. The policy's first predicted action is then compared between the real
images and the sim images (both, and one camera at a time), with the real state in every case. If the
sim looked like the bench the predictions would agree.

--look changes how the sim is lit and how its cameras respond; see sim_look.py. Without it: the
scene as so100_sim renders it.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'tools' / 'training'))
from sim_replay import Sim, CAMERAS, FPS, to_bgr, sheet  # noqa: E402
from sim_look import Look  # noqa: E402
from so100_expert.perception import Perception, Camera  # noqa: E402

BOWL = np.array([0.263, -0.1675])


def grasp_release(a, s):
    """Frames at which the real gripper closed on the block and let it go, from the gripper command and state."""
    held = (a[:, 5] < 0.0) & (s[:, 5] - a[:, 5] > 0.10) & (np.abs(np.gradient(s[:, 5])) < 0.01)
    opened = np.maximum.accumulate(s[:, 5] > 0.4)
    i = np.where(held & opened)[0]
    if len(i) == 0:
        return None, None
    tg = int(i[0])
    j = np.where((np.arange(len(a)) > tg + 5) & (s[:, 5] > s[tg, 5] + 0.15))[0]
    return tg, (int(j[0]) if len(j) else len(a) - 1)


class Scene:
    """Kinematic sim: arm at a recorded state, block on the table / in the gripper / in the bowl."""

    def __init__(self, look):
        self.sim = Sim(); self.look = look
        look.apply_model(self.sim.model)
        m = self.sim.model
        self.grip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
        self.pads = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('fixed_pad', 'moving_pad')]

    def start(self, s, a, block_xy, block_yaw):
        self.s, self.block0, self.yaw0 = s, np.array(block_xy, float), float(block_yaw)
        self.tg, self.tr = grasp_release(a, s)
        self.rel = None; self.dropped = None
        if self.tg is not None:
            sim, d = self.sim, self.sim.data
            sim.reset(s[self.tg], self.block0, self.yaw0)
            pad = np.mean([d.geom_xpos[p] for p in self.pads], 0)
            # slide the block sideways under the jaws (it was pushed about before the real grasp), keep it on the table
            c, sn = math.cos(self.yaw0), math.sin(self.yaw0); across = np.array([-sn, c])
            xy = self.block0 + across * float(across @ (pad[:2] - self.block0))
            sim.reset(s[self.tg], xy, self.yaw0)
            gp, gq = d.xpos[self.grip].copy(), d.xquat[self.grip].copy()
            bp, bq = d.xpos[sim.duplo].copy(), d.xquat[sim.duplo].copy()
            inv = np.zeros(4); mujoco.mju_negQuat(inv, gq)
            self.rel_p = np.zeros(3); mujoco.mju_rotVecQuat(self.rel_p, bp - gp, inv)
            self.rel_q = np.zeros(4); mujoco.mju_mulQuat(self.rel_q, inv, bq)
            self.rel = True

    def render(self, t):
        sim, d, m = self.sim, self.sim.data, self.sim.model
        sim.reset(self.s[t], self.block0, self.yaw0)
        if self.rel and t >= self.tg:
            a = sim.dq
            if t < self.tr:
                p = np.zeros(3); mujoco.mju_rotVecQuat(p, self.rel_p, d.xquat[self.grip]); p += d.xpos[self.grip]
                q = np.zeros(4); mujoco.mju_mulQuat(q, d.xquat[self.grip], self.rel_q)
                self.last = (p.copy(), q.copy())
            else:
                if self.dropped is None:       # where it was let go, down on the bowl's floor
                    sim.reset(self.s[self.tr], self.block0, self.yaw0)
                    p = np.zeros(3); mujoco.mju_rotVecQuat(p, self.rel_p, d.xquat[self.grip]); p += d.xpos[self.grip]
                    yaw = self.yaw0
                    self.dropped = (np.array([p[0], p[1], 0.004 + 0.0096]), np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
                    sim.reset(self.s[t], self.block0, self.yaw0)
                p, q = self.dropped
            d.qpos[a:a + 3] = p; d.qpos[a + 3:a + 7] = q
            mujoco.mj_forward(m, d)
        return {c: self.look.render(sim, c) for c in CAMERAS}


def tens(rgb, dev):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo'); ap.add_argument('checkpoint')
    ap.add_argument('--episodes', default='9,19,29,39,0,5,14,26'); ap.add_argument('--stride', type=int, default=6)
    ap.add_argument('--look', action='append', help='may be given several times'); ap.add_argument('--out', default=''); ap.add_argument('--sheet-episodes', type=int, default=2)
    ap.add_argument('--dump', default='', help='write low-res real/sim frame pairs to this .npz (for fitting a look)')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    from act_io import load_act
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post = load_act(a.checkpoint, dev)
    ds = LeRobotDataset(a.repo)
    ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
    per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
    looks = a.look or ['']

    def predict(ov, wr, q):
        policy.reset()
        obs = {'observation.state': torch.tensor(q, dtype=torch.float32).unsqueeze(0), 'observation.images.overhead_cam': ov, 'observation.images.wrist_cam': wr, 'task': ['']}
        with torch.no_grad():
            return post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy()

    # the real side, once: frames (uint8 RGB), states, the prediction from real images
    episodes = [int(x) for x in a.episodes.split(',')]
    real = []       # per episode: dict(S, A, blk, frames=[(t, {cam: rgb uint8}, p_rr)])
    for e in episodes:
        idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]
        ov0 = to_bgr(ds[int(idx[0])]['observation.images.overhead_cam'])
        bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        fr = []
        for t in range(0, len(idx), a.stride):
            f = ds[int(idx[t])]
            im = {c: np.ascontiguousarray(to_bgr(f['observation.images.' + c])[:, :, ::-1]) for c in CAMERAS}
            fr.append((t, im, predict(tens(im['overhead_cam'], dev), tens(im['wrist_cam'], dev), S[t])))
        real.append(dict(e=e, S=S, A=A, blk=blk, frames=fr))
    small = lambda x: cv2.resize(x, (160, 120), interpolation=cv2.INTER_AREA)   # noqa: E731
    names = ['real images, error against the recorded action', 'sim both cameras', 'sim overhead only', 'sim wrist only']
    for spec in looks:
        look = Look(spec); scene = Scene(look)
        out = Path(a.out or REPO / 'outputs' / 'gap') / (look.name or 'scene')[:120]; out.mkdir(parents=True, exist_ok=True)
        rows = []; imd = {c: [] for c in CAMERAS}; means = {c: [[], []] for c in CAMERAS}; dump = {c: [[], []] for c in CAMERAS}
        for n, r in enumerate(real):
            scene.start(r['S'], r['A'], r['blk'].xy, r['blk'].yaw)
            tg, tr = scene.tg, scene.tr; keep = []
            for t, im, p_rr in r['frames']:
                simf = scene.render(t); S = r['S']
                rt = {c: tens(im[c], dev) for c in CAMERAS}; stt = {c: tens(simf[c], dev) for c in CAMERAS}
                p_ss = predict(stt['overhead_cam'], stt['wrist_cam'], S[t])
                p_sr = predict(stt['overhead_cam'], rt['wrist_cam'], S[t])
                p_rs = predict(rt['overhead_cam'], stt['wrist_cam'], S[t])
                phase = 0 if tg is None or t < tg else (1 if t < tr else 2)
                rows.append([r['e'], t, phase, *np.abs(p_rr - r['A'][t]), *np.abs(p_ss - p_rr), *np.abs(p_sr - p_rr), *np.abs(p_rs - p_rr)])
                for c in CAMERAS:
                    r8, s8 = small(im[c]), small(simf[c])
                    imd[c].append(np.abs(r8.astype(float) - s8.astype(float)).mean()); means[c][0].append(r8.mean((0, 1))); means[c][1].append(s8.mean((0, 1)))
                    if a.dump:
                        dump[c][0].append(r8); dump[c][1].append(s8)
                keep.append((t, im, simf))
            if n < a.sheet_episodes:
                ks = [keep[i] for i in np.linspace(0, len(keep) - 1, 8).round().astype(int)]
                rr = {c: [np.ascontiguousarray(im[c][:, :, ::-1]) for _, im, _ in ks] for c in CAMERAS}
                ss = {c: [np.ascontiguousarray(sf[c][:, :, ::-1]) for _, _, sf in ks] for c in CAMERAS}
                for im, (t, _, _) in zip(rr['overhead_cam'], ks):
                    cv2.putText(im, 't=%.1fs%s' % (t / FPS, '' if tg is None else (' reach' if t < tg else (' carry' if t < tr else ' return'))), (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                sheet([rr['overhead_cam'], ss['overhead_cam'], rr['wrist_cam'], ss['wrist_cam']], ['real overhead', 'sim overhead', 'real wrist', 'sim wrist'], out / ('ep%d_pairs.png' % r['e']))
        R = np.array(rows); deg = np.degrees; res = {}
        print('look: %s   frames: %d   episodes %s' % (spec or 'scene (as so100_sim renders it)', len(R), a.episodes))
        if not a.quiet:
            print('mean |prediction - prediction from real images| over the 6 joints, deg (first row: real images against the recorded action)')
            print('%-48s %8s %8s %8s %8s' % ('', 'all', 'reach', 'carry', 'return'))
        for k, nm in enumerate(names):
            v = R[:, 3 + 6 * k: 9 + 6 * k]
            res[nm] = [deg(v.mean())] + [deg(v[R[:, 2] == ph].mean()) if (R[:, 2] == ph).any() else float('nan') for ph in (0, 1, 2)]
            if not a.quiet:
                print('%-48s %8.2f %8.2f %8.2f %8.2f' % (nm, *res[nm]))
        for c in CAMERAS:
            print('  %-13s mean |real - sim| at 160x120: %5.1f of 255   mean RGB real %s  sim %s' % (c, np.mean(imd[c]), np.round(np.mean(means[c][0], 0)), np.round(np.mean(means[c][1], 0))))
        np.save(out / 'rows.npy', R)
        if a.dump:
            np.savez_compressed(a.dump, **{'%s_%s' % (c, k): np.stack(dump[c][i]) for c in CAMERAS for i, k in enumerate(('real', 'sim'))})
        print('SCORE both %.2f  overhead only %.2f  wrist only %.2f deg   (reach/carry/return, both: %.1f %.1f %.1f)' % (
            res[names[1]][0], res[names[2]][0], res[names[3]][0], *res[names[1]][1:]), flush=True)


if __name__ == '__main__':
    main()
