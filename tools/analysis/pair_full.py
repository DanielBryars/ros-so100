import sys, numpy as np, cv2
sys.path.insert(0, 'tools'); sys.path.insert(0, 'tools/training')
from sim_replay import to_bgr
from sim_gap import Scene, REPO
from sim_look import Look
from so100_expert.perception import Perception, Camera
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('danbhf/so100_real_teleop_v0_clean')
ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
scene = Scene(Look(sys.argv[1])); e, ts = int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]
idx = np.where(ep == e)[0]; A, S = act[idx], st[idx]
ov0 = to_bgr(ds[int(idx[0])]['observation.images.overhead_cam']); bowl = per.find_bowl(ov0); blk = per.find_block(ov0, exclude_xy=bowl.xy, exclude_radius=0.13)
scene.start(S, A, blk.xy, blk.yaw); rows = []
for t in ts:
    f = ds[int(idx[t])]; sim = scene.render(t)
    for c in ('overhead_cam', 'wrist_cam'):
        rows.append(np.hstack([to_bgr(f['observation.images.' + c]), np.ascontiguousarray(sim[c][:, :, ::-1])]))
cv2.imwrite(sys.argv[4], np.vstack(rows))
