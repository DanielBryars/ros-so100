"""Where is the sim gripper, with the arm at the real measured joint angles, at the moment the real gripper closed on the block?"""
import sys, glob, csv, math, numpy as np, pandas as pd, mujoco
sys.path.insert(0, 'tools')
from sim_replay import Sim, JOINTS, FPS
root = 'F:/lerobot_data/danbhf/so100_real_teleop_v0_clean'
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + '/data/**/*.parquet', recursive=True))])
A = np.stack(df['action'].values).astype(float); S = np.stack(df['observation.state'].values).astype(float); ep = df['episode_index'].values
rows = {int(r['episode']): r for r in csv.DictReader(open('outputs/replay/so100_real_teleop_v0_clean_physics/replay.csv'))}
sim = Sim(); m, d = sim.model, sim.data
site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
pads = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('fixed_pad', 'moving_pad')]
out = []
for e in sorted(rows):
    i = np.where(ep == e)[0]; a, s = A[i], S[i]; r = rows[e]
    b0 = np.array([float(r['x0']), float(r['y0'])]); yaw = math.radians(float(r['yaw0_deg']))
    # grasp: the command is closed (< 0) and the measured gripper has stopped well short of it
    held = (a[:, 5] < 0.0) & (s[:, 5] - a[:, 5] > 0.10) & (np.abs(np.gradient(s[:, 5])) < 0.01)
    opened = np.maximum.accumulate(s[:, 5] > 0.4)
    idx = np.where(held & opened)[0]
    if len(idx) == 0: print('ep', e, 'no grasp found'); continue
    tg = int(idx[0])
    # the last frame before the lift at which the block has not moved: use the grasp frame itself
    sim.reset(s[tg], b0, yaw)
    tcp = d.site_xpos[site].copy(); pad = np.mean([d.geom_xpos[p] for p in pads], 0); jaw_gap = np.linalg.norm(d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]])
    # block frame: long axis along yaw
    c, sn = math.cos(yaw), math.sin(yaw); R = np.array([[c, sn], [-sn, c]])
    off = R @ (pad[:2] - b0)
    # physics replay up to the grasp frame: where is the sim arm then?
    sim.reset(s[0], b0, yaw)
    for t in range(tg + 1): sim.step(a[t])
    q = sim.q; mujoco.mj_forward(m, d); pad_p = np.mean([d.geom_xpos[p] for p in pads], 0)
    out.append([e, tg, s[tg, 5], pad[0], pad[1], pad[2], off[0], off[1], jaw_gap, *(np.degrees(q - s[tg])), pad_p[2], np.linalg.norm(pad_p[:2] - b0), int(r['in_bowl']), float(r['max_z']), b0[0], b0[1]])
o = np.array(out)
np.set_printoptions(suppress=True, linewidth=250)
print('ep  t_g  grip_state | kinematic at real state: pad mid x y z | offset along/across block (mm) | pad gap mm || physics replay at t_g: sim-real joint deg (6) | pad z | pad-block dist mm | in_bowl max_z')
for r in o:
    print('%2d %4d   %5.2f   | %.3f %.3f  z %5.1f mm | %5.1f %5.1f | %4.1f || %s | z %5.1f | %5.1f | %d %.3f' % (r[0], r[1], r[2], r[3], r[4], 1000 * r[5], 1000 * r[6], 1000 * r[7], 1000 * r[8], np.round(r[9:15], 1), 1000 * r[15], 1000 * r[16], r[17], r[18]))
ok = o[:, 17] == 1; lifted = o[:, 18] > 0.03
for name, sel in (('all', np.ones(len(o), bool)), ('in bowl', ok), ('lifted, not in bowl', lifted & ~ok), ('never lifted', ~lifted)):
    x = o[sel]
    print('%-20s n %2d  kinematic pad z mean %5.1f mm (sd %.1f)  horizontal pad-block mean %5.1f mm  | physics at t_g: pad z %5.1f mm, pad-block %5.1f mm, joint err mean %s' % (
        name, len(x), 1000 * x[:, 5].mean(), 1000 * x[:, 5].std(), 1000 * np.hypot(x[:, 6], x[:, 7]).mean(), 1000 * x[:, 15].mean(), 1000 * x[:, 16].mean(), np.round(x[:, 9:15].mean(0), 1)))
reach = np.hypot(o[:, 19], o[:, 20])
print('corr(kinematic pad z, block reach) = %.2f; fit z = %.1f mm + %.1f mm per 0.1 m of reach' % (np.corrcoef(o[:, 5], reach)[0, 1], *(1000 * np.polyfit(reach, o[:, 5], 1)[::-1] * np.array([1, 0.1]))))
np.save('outputs/replay/grasp_geometry.npy', o)
