import sys, glob, csv, math, numpy as np, pandas as pd, mujoco
sys.path.insert(0, 'tools')
from sim_replay import Sim, FPS
root = 'F:/lerobot_data/danbhf/so100_real_teleop_v0_clean'
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(root + '/data/**/*.parquet', recursive=True))])
A = np.stack(df['action'].values).astype(float); S = np.stack(df['observation.state'].values).astype(float); ep = df['episode_index'].values
rows = {int(r['episode']): r for r in csv.DictReader(open('outputs/replay/so100_real_teleop_v0_clean_physics/replay.csv'))}
sim = Sim(); m, d = sim.model, sim.data
pads = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('fixed_pad', 'moving_pad')]
for e in [int(x) for x in sys.argv[1].split(',')]:
    i = np.where(ep == e)[0]; a, s = A[i], S[i]; r = rows[e]
    sim.reset(s[0], [float(r['x0']), float(r['y0'])], math.radians(float(r['yaw0_deg'])))
    print('ep %d   t | action lift elbow wflex grip | real state | sim state | sim pad z mm, block z mm | actuator force lift elbow' % e)
    for t in range(len(a)):
        sim.step(a[t]); q = sim.q
        if 60 <= t <= 175 and t % 5 == 0:
            pz = np.mean([d.geom_xpos[p][2] for p in pads])
            print('%4d | %s | %s | %s | %5.1f %5.1f | %s' % (t, np.round(a[t, [1, 2, 3, 5]], 2), np.round(s[t, [1, 2, 3, 5]], 2), np.round(q[[1, 2, 3, 5]], 2), 1000 * pz, 1000 * sim.block[2], np.round(d.actuator_force[sim.aid][[1, 2]], 2)))
