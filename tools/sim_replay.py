"""Replay recorded episodes in the MuJoCo scene, offline (no ROS), to compare the sim with the real bench.

    <python with mujoco + lerobot> tools/sim_replay.py <repo_id> [--episodes 0,5,9 | all] [--out outputs/replay/<name>]
        [--mode physics|kinematic] [--max-velocity 0] [--max-lag 0] [--droop 0.118,0.165] [--jaw-offset 0.06] [--save-frames] [--floor mat]

physics    the recorded actions drive the sim's position actuators at 30 Hz from the episode's first
           state, the block starts where the overhead detector sees it in the episode's first frame.
           Scores each episode like tools/policy_eval_sim.py (block centre inside the bowl rim, z < 0.06)
           and reports how far the sim's joints are from the recorded states.
kinematic  the arm is set to the recorded state every frame (no physics, the block stays where it
           started): renders that match the real frames pose for pose, to compare the cameras.

--save-frames writes <out>/ep<N>.npz with the sim frames (overhead, wrist, uint8 RGB), sim states and
block track; a contact sheet real against sim is always written for the first few episodes.
Use HF_LEROBOT_HOME to point at the datasets.
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
from so100_expert.perception import Perception, Camera  # noqa: E402

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
CAMERAS = ['overhead_cam', 'wrist_cam']
BOWL = np.array([0.262, -0.168])      # scenes/so100_with_wrist_cam.xml
BOWL_R = 0.075
FPS = 30.0
JAW_TIP = np.array([-0.0102, -0.0002, -0.1045])     # fixed jaw tip in the gripper body's frame (so100_expert/kinematics.py)


def two_block_xml(path, n=2):
    """The scene file's text with n blocks in it: bodies 'duplo2' (joint 'duplo2_joint', geoms 'duplo2_body' and
    'stud2_N'), 'duplo3' and so on, each a copy of the 'duplo' body and of every contact pair that names one of its
    geoms. Made from the one-block scene each time it is loaded, so the blocks are the same block and the scene file
    stays as it is."""
    import re
    x = Path(path).read_text(encoding='utf-8')
    ren = lambda t, k: t.replace('name="duplo"', 'name="duplo%d"' % k).replace('duplo_joint', 'duplo%d_joint' % k).replace('duplo_body', 'duplo%d_body' % k).replace('stud_', 'stud%d_' % k)      # noqa: E731
    body = re.search(r'[ \t]*<body name="duplo" pos="[^"]*">.*?</body>\n', x, re.S).group(0); assert body.count('<body') == 1
    pairs = re.findall(r'[ \t]*<pair [^>]*geom2="(?:duplo_body|stud_\d+)"[^>]*/>\n', x); assert len(pairs) == 10, len(pairs)
    more = ''.join(re.sub(r'pos="[^"]*"', 'pos="%.3f 0.175 0.0096"' % (0.235 - 0.1 * (k - 2)), ren(body, k), count=1) for k in range(2, n + 1))      # beside the first; every reset places them all
    x = x.replace(body, body + more).replace('  </contact>', ''.join(ren(t, k) for k in range(2, n + 1) for t in pairs) + '  </contact>')
    mesh = re.search(r'meshdir="([^"]*)"', x).group(1)      # a model loaded from text has no directory of its own
    return x.replace('meshdir="%s"' % mesh, 'meshdir="%s"' % (Path(path).parent / mesh).resolve().as_posix())


class Sim:
    """The scene as so100_sim/sim_node.py loads it (floor 'mat'), stepped by hand."""

    def __init__(self, scene='so100_with_wrist_cam.xml', floor='mat', width=640, height=480, droop=None, jaw_offset=0.0, jaw_give=0.0, blocks=1):
        """blocks=2: a second, identical block in the scene (two_block_xml), placed by reset(..., block2=(x, y, yaw))
        and read by block2 and block2_yaw(). blocks=3: a third as well (reset(..., block3=...)); every block's body id
        is in `duplos`, its place block_at(k) and heading block_yaw(duplos[k]).
        droop=(m per m, from reach m): emulate the real arm standing lower than its joint readings say
        (touch tests, E17): the model's shoulder lift is offset so that the jaw tip is lower by
        slope * (reach - from), and q, reset and set_arm speak in the readings the real arm would give.
        jaw_offset (rad): the model's gripper joint is this much further open than the reading, as the real
        jaws stand wider than the model's at the same reading (tools/analysis/jaw_opening.py).
        jaw_give (rad): further opening while both jaws are on the block: the real jaws give under the
        grasp, so the real gripper reads about 0.135 rad on the block where the model's rigid jaws read 0.31."""
        self.droop = droop; self.jaw_offset = jaw_offset; self.jaw_give = jaw_give; self.delta = np.zeros(6)
        m = self.model = mujoco.MjModel.from_xml_string(two_block_xml(REPO / 'scenes' / scene, blocks)) if blocks > 1 else mujoco.MjModel.from_xml_path(str(REPO / 'scenes' / scene))
        if floor in ('black', 'mat'):          # tools/vr/vr_common.py load_scene / matte_black_floor
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor'); mid = m.geom_matid[gid]
            m.mat_texid[mid, :] = -1
            m.mat_rgba[mid] = [0.02, 0.02, 0.02, 1.0] if floor == 'black' else [0.11, 0.095, 0.09, 1.0]
            m.mat_reflectance[mid] = 0.0; m.mat_specular[mid] = 0.0; m.mat_shininess[mid] = 0.0
        d = self.data = mujoco.MjData(m)
        for _ in range(100):
            mujoco.mj_step(m, d)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid]); self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
        dj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'duplo_joint')
        self.dq, self.dv = m.jnt_qposadr[dj], m.jnt_dofadr[dj]
        self.duplo = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'duplo')
        self.duplo2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'duplo2')          # -1 in the one-block scene
        self.dq2 = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'duplo2_joint')] if self.duplo2 >= 0 else -1
        self.duplos = [self.duplo] + [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'duplo%d' % k) for k in range(2, blocks + 1)]
        self.dqs = [self.dq] + [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'duplo%d_joint' % k)] for k in range(2, blocks + 1)]
        self.qpos0 = d.qpos.copy(); self.qvel0 = d.qvel.copy()
        self.cam = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMERAS}
        self.renderer = mujoco.Renderer(m, height, width)
        self.debt = 0.0
        self.scratch = mujoco.MjData(m); self.grip_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'gripper')

    def jaws_on(self, block=None):
        """How many of the two jaws touch the block (body id; default the first block): 0, 1 or 2."""
        m, d = self.model, self.data; on = set(); block = self.duplo if block is None else block
        for c in d.contact[:d.ncon]:
            b = (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
            if block in b:
                on.add(m.body(b[0] if b[1] == block else b[1]).name)
        return ('gripper' in on) + ('moving_jaw' in on)

    def held(self):
        """Both jaws touching a block."""
        return any(self.jaws_on(b) == 2 for b in self.duplos)

    def sag(self, q):
        """Joint offsets that put the model where the real arm is when its joints read q."""
        out = np.zeros(6); out[5] = self.jaw_offset + (self.jaw_give if self.jaw_give and self.held() else 0.0)
        if not self.droop:
            return out
        m, d = self.model, self.scratch
        d.qpos[:] = self.qpos0; d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        tip = d.xpos[self.grip_body] + d.xmat[self.grip_body].reshape(3, 3) @ JAW_TIP
        dz = max(0.0, self.droop[0] * (math.hypot(tip[0], tip[1]) - self.droop[1]))
        jac = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jac, None, tip, self.grip_body)
        dzdq = jac[2, self.vadr[1]]                  # tip height per rad of shoulder lift
        if dz > 0 and abs(dzdq) > 0.05:
            out[1] = -dz / dzdq
        return out

    def reset(self, q, block_xy, block_yaw, block2=None, block3=None):
        m, d = self.model, self.data; more = [b for b in (block2, block3) if b is not None]
        assert len(more) == len(self.duplos) - 1 and (block3 is None or block2 is not None), 'block2 and block3 (x, y, yaw) are given for the blocks the scene has, and only for them'
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos0; d.qvel[:] = 0.0
        self.delta = self.sag(q); q = np.asarray(q, float) + self.delta
        d.qpos[self.qadr] = q
        a = self.dq
        d.qpos[a:a + 2] = block_xy
        d.qpos[a + 3:a + 7] = [math.cos(block_yaw / 2), 0.0, 0.0, math.sin(block_yaw / 2)]
        for a, blk in zip(self.dqs[1:], more):
            d.qpos[a:a + 2] = blk[:2]
            d.qpos[a + 3:a + 7] = [math.cos(blk[2] / 2), 0.0, 0.0, math.sin(blk[2] / 2)]
        d.ctrl[self.aid] = np.clip(q, m.actuator_ctrlrange[self.aid, 0], m.actuator_ctrlrange[self.aid, 1])
        mujoco.mj_forward(m, d)
        self.debt = 0.0

    def set_arm(self, q):
        self.delta = self.sag(q)
        self.data.qpos[self.qadr] = np.asarray(q, float) + self.delta; self.data.qvel[self.vadr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def step(self, command, dt=1.0 / FPS):
        m, d = self.model, self.data
        self.delta = self.sag(command)
        d.ctrl[self.aid] = np.clip(command + self.delta, m.actuator_ctrlrange[self.aid, 0], m.actuator_ctrlrange[self.aid, 1])
        self.debt += dt
        n = int(self.debt / m.opt.timestep + 1e-9)
        self.debt -= n * m.opt.timestep
        for _ in range(n):
            mujoco.mj_step(m, d)

    q = property(lambda self: self.data.qpos[self.qadr] - self.delta)       # as the real arm's joints would read
    block = property(lambda self: self.data.xpos[self.duplo].copy())
    block2 = property(lambda self: self.data.xpos[self.duplo2].copy())

    def block_at(self, k):
        return self.data.xpos[self.duplos[k]].copy()

    def block_obstructed(self):
        """True if a block touches anything but the table as it lies now: the arm, the bowl, another block.
        For checking a start: a block cannot be put where the resting arm or the bowl's rim is."""
        b = self.model.geom_bodyid; d = set(self.duplos)
        return any((b[c.geom1] in d and b[c.geom2] != 0) or (b[c.geom2] in d and b[c.geom1] != 0) for c in self.data.contact[:self.data.ncon])

    def block_yaw(self, body=None):
        w, x, y, z = self.data.xquat[self.duplo if body is None else body]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def block2_yaw(self):
        return self.block_yaw(self.duplo2)

    def render(self, cam):
        self.renderer.update_scene(self.data, camera=self.cam[cam])
        return self.renderer.render().copy()       # RGB uint8

    def bodies(self, cam):
        """Body id per pixel (-1: nothing), from a segmentation render."""
        if getattr(self, 'seg', None) is None:
            self.seg = mujoco.Renderer(self.model, self.renderer.height, self.renderer.width)
            self.seg.enable_segmentation_rendering()
        self.seg.update_scene(self.data, camera=self.cam[cam])
        s = self.seg.render()
        g = np.clip(s[:, :, 0], 0, self.model.ngeom - 1)
        return np.where(s[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), self.model.geom_bodyid[g], -1)


def to_bgr(t):       # lerobot image tensor (C, H, W) float 0..1 RGB -> BGR uint8
    return np.ascontiguousarray((t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1])


def sheet(rows, labels, path, scale=0.5):
    """rows: list of lists of BGR images (one list per row)."""
    out = []
    for r, lab in zip(rows, labels):
        ims = [cv2.resize(i, None, fx=scale, fy=scale) for i in r]
        cv2.putText(ims[0], lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        out.append(np.hstack(ims))
    cv2.imwrite(str(path), np.vstack(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo'); ap.add_argument('--episodes', default='all'); ap.add_argument('--out', default='')
    ap.add_argument('--mode', default='physics', choices=['physics', 'kinematic'])
    ap.add_argument('--max-velocity', type=float, default=0.0, help='rad/s cap on the command, as the real driver has (0: none)')
    ap.add_argument('--max-lag', type=float, default=0.0, help='rad the capped command may run ahead of the measured joint, as the real driver has (0: none)')
    ap.add_argument('--save-frames', action='store_true'); ap.add_argument('--floor', default='mat')
    ap.add_argument('--substeps', type=int, default=1, help='driver ticks per recorded frame (the real driver runs faster than 30 Hz)')
    ap.add_argument('--sheets', type=int, default=4, help='contact sheets for the first N episodes')
    ap.add_argument('--tail', type=float, default=1.0, help='s the sim runs on after the last frame before scoring')
    ap.add_argument('--droop', default='', help='"<m per m>,<from reach m>": emulate the real arm standing lower than its joints read, e.g. 0.118,0.165 (see Sim)')
    ap.add_argument('--jaw-offset', type=float, default=0.0, help="rad the real jaws stand wider than the model's at the same reading, e.g. 0.06 (see Sim)")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo)
    ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
    eps = [int(e) for e in (np.unique(ep) if a.episodes == 'all' else a.episodes.split(','))]
    out = Path(a.out or REPO / 'outputs' / 'replay' / (a.repo.split('/')[-1] + '_' + a.mode)); out.mkdir(parents=True, exist_ok=True)
    per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
    sim = Sim(floor=a.floor, droop=tuple(float(v) for v in a.droop.split(',')) if a.droop else None, jaw_offset=a.jaw_offset)
    rows = []
    for n, e in enumerate(eps):
        idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]; T = len(idx)
        f0 = ds[int(idx[0])]
        ov0 = to_bgr(f0['observation.images.overhead_cam'])
        bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        if blk is None:
            print('ep %d: no block in the first frame, skipped' % e); continue
        sim.reset(S[0], blk.xy, blk.yaw)
        want = n < a.sheets or a.save_frames
        keep = np.linspace(0, T - 1, 8).round().astype(int) if not a.save_frames else np.arange(T)
        Q = np.zeros((T, 6)); B = np.zeros((T, 3)); frames = {c: [] for c in CAMERAS}
        cmd = S[0].copy(); lifted = 0.0
        for t in range(T):
            if a.mode == 'physics':
                target = A[t]
                # the real driver (so100_telemetry joint_state_publisher.drive): the setpoint moves towards the
                # command at max_velocity and may not run more than max_lag ahead of the measured joint
                for _ in range(a.substeps):
                    cmd = cmd + np.clip(target - cmd, -a.max_velocity / FPS / a.substeps, a.max_velocity / FPS / a.substeps) if a.max_velocity > 0 else target
                    if a.max_lag > 0:
                        cmd = np.clip(cmd, sim.q - a.max_lag, sim.q + a.max_lag)
                    sim.step(cmd, 1.0 / FPS / a.substeps)
            else:
                sim.set_arm(S[t])
            Q[t] = sim.q; B[t] = sim.block; lifted = max(lifted, B[t, 2])
            if want and t in keep:
                for c in CAMERAS:
                    frames[c].append(sim.render(c))
        if a.mode == 'physics':
            for _ in range(int(a.tail * FPS)):
                sim.step(cmd)
        b1 = sim.block
        ok = int(bool(np.linalg.norm(b1[:2] - BOWL) < BOWL_R and b1[2] < 0.06)) if a.mode == 'physics' else -1
        err = np.degrees(np.abs(Q - S))
        rows.append([e, T, round(float(blk.xy[0]), 3), round(float(blk.xy[1]), 3), round(math.degrees(blk.yaw)), round(float(b1[0]), 3), round(float(b1[1]), 3), round(float(b1[2]), 3),
                     round(float(lifted), 3), ok] + [round(float(v), 1) for v in err.mean(0)] + [round(float(err.max()), 1)])
        print('ep %2d  %3d frames  block %.3f,%.3f yaw %4d -> %.3f,%.3f z %.3f  max z %.3f  %s  |sim - real state| mean deg %s  max %.1f' % (
            e, T, blk.xy[0], blk.xy[1], math.degrees(blk.yaw), b1[0], b1[1], b1[2], lifted,
            {1: 'IN BOWL', 0: 'not in bowl', -1: ''}[ok], np.round(err.mean(0), 1), err.max()), flush=True)
        np.savez_compressed(out / ('ep%d_traj.npz' % e), q=Q, block=B, state=S, action=A, block0=np.array([blk.xy[0], blk.xy[1], blk.yaw]))
        if a.save_frames:
            np.savez_compressed(out / ('ep%d.npz' % e), **{c: np.stack(frames[c]) for c in CAMERAS})
        if n < a.sheets:
            ks = keep if not a.save_frames else np.linspace(0, T - 1, 8).round().astype(int)
            real = {c: [to_bgr(ds[int(idx[k])]['observation.images.' + c]) for k in ks] for c in CAMERAS}
            simf = {c: [frames[c][list(keep).index(k)][:, :, ::-1] for k in ks] for c in CAMERAS}
            for c in CAMERAS:
                for im, k in zip(real[c], ks):
                    cv2.putText(im, 't=%.1fs' % (k / FPS), (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            sheet([real['overhead_cam'], simf['overhead_cam'], real['wrist_cam'], simf['wrist_cam']],
                  ['real overhead', 'sim overhead (%s)' % a.mode, 'real wrist', 'sim wrist (%s)' % a.mode], out / ('ep%d_sheet.png' % e))
    if rows:
        import csv
        with open(out / 'replay.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['episode', 'frames', 'x0', 'y0', 'yaw0_deg', 'x1', 'y1', 'z1', 'max_z', 'in_bowl'] + ['err_' + j for j in JOINTS] + ['err_max'])
            w.writerows(rows)
        if a.mode == 'physics':
            print('in the bowl: %d of %d; lifted above 3 cm: %d' % (sum(r[9] for r in rows), len(rows), sum(r[8] > 0.03 for r in rows)))
        print('mean |sim - real state| deg per joint:', np.round(np.mean([r[10:16] for r in rows], 0), 1), '->', out)


if __name__ == '__main__':
    main()
