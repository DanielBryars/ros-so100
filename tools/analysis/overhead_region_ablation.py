"""Which part of the overhead image moves the policy? Composites of real and sim pixels by region (arm, bowl, block, background)."""
import sys, numpy as np, cv2, torch, mujoco
sys.path.insert(0, 'tools'); sys.path.insert(0, 'tools/training')
from sim_replay import CAMERAS, to_bgr
from sim_gap import Scene, tens, REPO
from sim_look import Look
from act_io import load_act
from so100_expert.perception import Perception, Camera
from lerobot.datasets.lerobot_dataset import LeRobotDataset
dev = 'cuda'; policy, pre, post = load_act('outputs/train/real_teleop_v0_b8_T7/final', dev)
ds = LeRobotDataset('danbhf/so100_real_teleop_v0_clean')
ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
look = Look(sys.argv[1] if len(sys.argv) > 1 else ''); scene = Scene(look); m = scene.sim.model
seg = mujoco.Renderer(m, 480, 640); seg.enable_segmentation_rendering()
body = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('bowl', 'duplo', 'base', 'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'wrist_cam_mount', 'moving_jaw')}
arm_b = [body[n] for n in ('base', 'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'wrist_cam_mount', 'moving_jaw')]
gb = m.geom_bodyid
def masks():
    seg.update_scene(scene.sim.data, camera=scene.sim.cam['overhead_cam']); s = seg.render(); gid = s[:, :, 0]; typ = s[:, :, 1]
    isgeom = typ == int(mujoco.mjtObj.mjOBJ_GEOM); b = np.where(isgeom, gb[np.clip(gid, 0, m.ngeom - 1)], -1)
    return {'arm': np.isin(b, arm_b), 'bowl': b == body['bowl'], 'block': b == body['duplo']}
def dil(x, k): return cv2.dilate(x.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
def predict(ov, wr, q):
    policy.reset()
    obs = {'observation.state': torch.tensor(q, dtype=torch.float32).unsqueeze(0), 'observation.images.overhead_cam': tens(ov, dev), 'observation.images.wrist_cam': tens(wr, dev), 'task': ['']}
    with torch.no_grad(): return post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy()
res = {}; saved = False
for e in (9, 19, 29, 39, 0, 5, 14, 26):
    idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]
    ov0 = to_bgr(ds[int(idx[0])]['observation.images.overhead_cam']); bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy, exclude_radius=0.13)
    scene.start(S, A, blk.xy, blk.yaw)
    for t in range(0, len(idx), 8):
        f = ds[int(idx[t])]; real = np.ascontiguousarray(to_bgr(f['observation.images.overhead_cam'])[:, :, ::-1]); wr = np.ascontiguousarray(to_bgr(f['observation.images.wrist_cam'])[:, :, ::-1])
        sim = scene.render(t)['overhead_cam']; mk = masks()
        arm, bowlm, blockm = dil(mk['arm'], 13), dil(mk['bowl'], 7), dil(mk['block'], 9)
        fg = arm | bowlm | blockm
        def comp(base, other, mask):
            o = base.copy(); o[mask] = other[mask]; return o
        variants = {
            'sim (whole image)': sim,
            'sim, blurred 1.2 px': cv2.GaussianBlur(sim, (0, 0), 1.2),
            'sim + real arm region': comp(sim, real, arm),
            'sim + real bowl region': comp(sim, real, bowlm),
            'sim + real block region': comp(sim, real, blockm),
            'sim + real background': comp(sim, real, ~fg),
            'sim + real arm, bowl, block (sim background only)': comp(sim, real, fg),
            'real + sim arm region': comp(real, sim, arm),
            'real + sim bowl region': comp(real, sim, bowlm),
            'real + sim block region': comp(real, sim, blockm),
            'real + sim background': comp(real, sim, ~fg),
            'real, top 85 rows (beyond the bench) from sim': np.vstack([sim[:85], real[85:]]),
        }
        p0 = predict(real, wr, S[t])
        for k, im in variants.items():
            res.setdefault(k, []).append(np.abs(predict(im, wr, S[t]) - p0).mean())
        if not saved and e == 9 and t >= 104:
            ks = list(variants)
            cv2.imwrite('outputs/gap/overhead_ablate_examples.png', np.vstack([np.hstack([cv2.resize(variants[k][:, :, ::-1], (320, 240)) for k in ks[i:i + 4]]) for i in range(0, 12, 4)])); saved = True
print('look:', look.spec or 'scene')
print('overhead image variant (wrist image real, state real): mean |prediction - prediction from the real image|, deg; %d frames' % len(res['sim (whole image)']))
for k, v in res.items(): print('  %-52s %6.2f' % (k, np.degrees(np.mean(v))))
