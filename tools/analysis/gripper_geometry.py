import sys, math, numpy as np, mujoco
sys.path.insert(0, 'tools')
from sim_replay import Sim
sim = Sim(); m, d = sim.model, sim.data
g = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('fixed_pad', 'moving_pad')}
for n, i in g.items():
    print(n, 'type', m.geom_type[i], 'size (half, m)', np.round(m.geom_size[i], 4), 'body', m.body(m.geom_bodyid[i]).name, 'pos in body', np.round(m.geom_pos[i], 4))
# collision geoms of the gripper and jaw bodies
for b in ('gripper', 'moving_jaw'):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
    print(b, [(m.geom(i).name or 'geom%d' % i, int(m.geom_type[i]), int(m.geom_contype[i]), int(m.geom_group[i])) for i in range(m.ngeom) if m.geom_bodyid[i] == bid])
rest = np.array([0.6, -0.5, 1.2, 0.0, 0.0, 0.0])    # a grasp-like pose: wrist roll 0 so the jaws are side by side
fromto = np.zeros(6)
print('gripper angle (rad) -> distance between the pad surfaces (mm), pad centres (mm)')
for th in (-0.174, -0.1, 0.0, 0.1, 0.135, 0.2, 0.3, 0.4, 0.5, 0.8):
    q = rest.copy(); q[5] = th; sim.reset(q, [0.5, 0.3], 0.0)
    dist = mujoco.mj_geomDistance(m, d, g['fixed_pad'], g['moving_pad'], 1.0, fromto)
    print('  %6.3f  %6.1f  %6.1f' % (th, 1000 * dist, 1000 * np.linalg.norm(d.geom_xpos[g['fixed_pad']] - d.geom_xpos[g['moving_pad']])))
# lowest point of each pad box in the world at a grasp pose
def lowest(i):
    R = d.geom_xmat[i].reshape(3, 3); c = d.geom_xpos[i]; s = m.geom_size[i]
    return min((c + R @ (np.array(sg) * s))[2] for sg in ((a, b, cc) for a in (-1, 1) for b in (-1, 1) for cc in (-1, 1)))
o = np.load('outputs/replay/grasp_geometry.npy')
import glob, pandas as pd
root = 'F:/lerobot_data/danbhf/so100_real_teleop_v0_clean'
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + '/data/**/*.parquet', recursive=True))])
S = np.stack(df['observation.state'].values).astype(float); A = np.stack(df['action'].values).astype(float); ep = df['episode_index'].values
low = []; site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
for r in o:
    i = np.where(ep == int(r[0]))[0]; s = S[i][int(r[1])]
    sim.reset(s, [0.6, 0.3], 0.0)      # block out of the way
    low.append([min(lowest(g['fixed_pad']), lowest(g['moving_pad'])), max(lowest(g['fixed_pad']), lowest(g['moving_pad'])), d.site_xpos[site][2], r[19], r[20], S[i][int(r[1])][5], (S[i] - A[i])[int(r[1]), 1], (S[i] - A[i])[int(r[1]), 2]])
low = np.array(low); reach = np.hypot(low[:, 3], low[:, 4])
print('at the real grasp, arm at the measured angles: lowest pad corner z mean %.1f mm (sd %.1f, min %.1f, max %.1f); the other pad %.1f mm; gripperframe site z %.1f mm' % (
    1000 * low[:, 0].mean(), 1000 * low[:, 0].std(), 1000 * low[:, 0].min(), 1000 * low[:, 0].max(), 1000 * low[:, 1].mean(), 1000 * low[:, 2].mean()))
print('lowest pad corner against reach: %.1f mm at 0.10 m, %.1f mm at 0.35 m (linear fit, corr %.2f)' % (*(1000 * np.polyval(np.polyfit(reach, low[:, 0], 1), [0.10, 0.35])), np.corrcoef(reach, low[:, 0])[0, 1]))
print('real state - action at the grasp, deg: shoulder lift mean %.1f, elbow mean %.1f' % (np.degrees(low[:, 6]).mean(), np.degrees(low[:, 7]).mean()))
print('real gripper state while holding the block: mean %.3f rad, sd %.3f' % (low[:, 5].mean(), low[:, 5].std()))
