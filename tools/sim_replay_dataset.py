"""Make a sim dataset out of recorded episodes: replay each episode's recorded commands in the MuJoCo scene
and store what the sim's joints and cameras show, in the same LeRobot layout as the source. Offline, no ROS.

    <python with mujoco + lerobot> tools/sim_replay_dataset.py <source repo_id> <new repo_id>
        [--look bench] [--max-velocity 1.5 --max-lag 0.2] [--val 9,19,29,39] [--val-every 10]
        [--episodes all|0,5,9] [--root <dir>] [--dry]

Per source episode: the block starts where the overhead detector sees it in the episode's first frame, the
arm at the episode's first joint state. Then, tick by tick at 30 Hz: the observation is the sim's joint
readings and its two rendered pictures (the look of so100_sim/look.py), the action is the source episode's
recorded action for that tick, and that action drives the sim through the real driver's limits
(sim_replay.py does the same; --max-velocity and --max-lag as in dual_arm.launch.py). An episode is kept
only if the block ends in the bowl, scored as tools/sim_policy_eval.py does.

Order: the trainer (tools/training/train_act.py --val_every) holds out every Nth episode of each dataset.
The source episodes named by --val are put at those positions (9, 19, ... for --val-every 10) when their
replay delivers, so that the places a policy has not seen on the real arm are unseen in the sim too; the
rest follow in source order. meta/sim_replay.json records, per new episode, the source episode, the block's
start and the options. --dry: replay and report only, write nothing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
from sim_replay import Sim, CAMERAS, FPS, BOWL, BOWL_R, JOINTS, to_bgr  # noqa: E402
from sim_look import Look  # noqa: E402
from so100_expert.perception import Perception, Camera  # noqa: E402

FEATURE_NAMES = [j + '.pos' for j in JOINTS]          # so100_lerobot/units.py


def replay(sim, look, S, A, block, max_velocity, max_lag, tail, render):
    """-> delivered?, [(state, {camera: picture}, action)] (pictures only if render)"""
    sim.reset(S[0], block[:2], block[2]); cmd = S[0].copy(); frames = []
    for t in range(len(A)):
        frames.append((sim.q.astype(np.float32), {c: look.render(sim, c) for c in CAMERAS} if render else None, A[t].astype(np.float32)))
        cmd = cmd + np.clip(A[t] - cmd, -max_velocity / FPS, max_velocity / FPS) if max_velocity > 0 else A[t]
        if max_lag > 0:
            cmd = np.clip(cmd, sim.q - max_lag, sim.q + max_lag)
        sim.step(cmd)
    for _ in range(int(tail * FPS)):
        sim.step(cmd)
    b = sim.block
    return bool(np.linalg.norm(b[:2] - BOWL) < BOWL_R and b[2] < 0.06), frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('repo'); ap.add_argument('--look', default='bench')
    ap.add_argument('--max-velocity', type=float, default=1.5); ap.add_argument('--max-lag', type=float, default=0.2); ap.add_argument('--tail', type=float, default=1.0)
    ap.add_argument('--val', default='9,19,29,39', help='source episodes held out when the source was trained on'); ap.add_argument('--val-every', type=int, default=10)
    ap.add_argument('--episodes', default='all'); ap.add_argument('--root', default=''); ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import hw_to_dataset_features
    src = LeRobotDataset(a.source); ep = np.array(src.hf_dataset['episode_index'])
    act = np.array(src.hf_dataset['action'], np.float64); st = np.array(src.hf_dataset['observation.state'], np.float64)
    task = src[0]['task']
    per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
    look = Look(a.look); sim = Sim(); look.apply_model(sim.model)
    eps = [int(e) for e in (np.unique(ep) if a.episodes == 'all' else a.episodes.split(','))]

    # pass 1, no pictures: which replays deliver
    good = {}
    for e in eps:
        idx = np.where(ep == e)[0]; im = to_bgr(src[int(idx[0])]['observation.images.overhead_cam'])
        bowl = per.find_bowl(im); b = per.find_block(im, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
        if b is None:
            print('source episode %d: no block in the first frame, left out' % e); continue
        block = (float(b.xy[0]), float(b.xy[1]), float(b.yaw))
        ok, _ = replay(sim, look, st[idx], act[idx], block, a.max_velocity, a.max_lag, a.tail, False)
        print('source episode %2d: block %.3f, %.3f, %4.0f deg  %s' % (e, block[0], block[1], math.degrees(block[2]), 'delivered' if ok else 'not delivered, left out'), flush=True)
        if ok:
            good[e] = block
    val = [int(v) for v in a.val.split(',') if v]; held = [e for e in val if e in good]; rest = [e for e in sorted(good) if e not in val]
    order = []
    while rest:          # a --val episode goes to a held-out position or is left out: it must never be trained on
        at_val = a.val_every > 0 and len(order) % a.val_every == a.val_every - 1
        order.append(held.pop(0) if at_val and held else rest.pop(0))
    if held and a.val_every > 0 and len(order) % a.val_every == a.val_every - 1:
        order.append(held.pop(0))
    if held:
        print('left out for want of a held-out position: source episodes %s' % held)
    slots = [i for i in range(len(order)) if a.val_every > 0 and i % a.val_every == a.val_every - 1]
    print('%d of %d replays deliver. New order (source episodes): %s' % (len(good), len(eps), order))
    print('held out by the trainer (every %dth): new episodes %s = source %s' % (a.val_every, slots, [order[i] for i in slots]))
    if a.dry:
        return

    hw = {n: float for n in FEATURE_NAMES}; hw.update({c: (480, 640, 3) for c in CAMERAS})
    features = {**hw_to_dataset_features({n: float for n in FEATURE_NAMES}, 'action'), **hw_to_dataset_features(hw, 'observation')}
    ds = LeRobotDataset.create(a.repo, int(FPS), features, root=a.root or None, robot_type=src.meta.robot_type, use_videos=True, image_writer_threads=4)
    record = {'source': a.source, 'look': a.look, 'max_velocity': a.max_velocity, 'max_lag': a.max_lag, 'scene': 'scenes/so100_with_wrist_cam.xml', 'episodes': []}
    for n, e in enumerate(order):
        idx = np.where(ep == e)[0]
        ok, frames = replay(sim, look, st[idx], act[idx], good[e], a.max_velocity, a.max_lag, a.tail, True)
        assert ok, 'the replay of source episode %d did not repeat' % e
        for q, pics, action in frames:
            ds.add_frame({**{'observation.images.' + c: pics[c] for c in CAMERAS}, 'observation.state': q, 'action': action, 'task': task})
        ds.save_episode(parallel_encoding=False)
        err = np.degrees(np.abs(np.array([f[0] for f in frames], np.float64) - st[idx])).mean(0)
        record['episodes'].append({'episode': n, 'source_episode': e, 'frames': len(frames), 'block_xy_yaw': [round(v, 4) for v in good[e]], 'held_out_slot': n in slots,
                                   'mean_abs_state_difference_deg': [round(float(v), 2) for v in err]})
        print('episode %2d (source %2d): %d frames, sim against real joint readings %s deg' % (n, e, len(frames), np.round(err, 1)), flush=True)
    ds.stop_image_writer(); ds.finalize()
    (Path(ds.root) / 'meta' / 'sim_replay.json').write_text(json.dumps(record, indent=1))
    print('wrote %s: %d episodes, %d frames' % (ds.root, ds.meta.total_episodes, ds.meta.total_frames))


if __name__ == '__main__':
    main()
