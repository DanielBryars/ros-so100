"""Make a sim dataset out of recorded episodes: replay each episode's recorded commands in the MuJoCo scene
and store what the sim's joints and cameras show, in the same LeRobot layout as the source. Offline, no ROS.

    <python with mujoco + lerobot> tools/sim_replay_dataset.py <source repo_id> <new repo_id>
        [--look bench] [--max-velocity 1.5 --max-lag 0.2] [--val 9,19,29,39] [--val-every 10]
        [--episodes all|0,5,9] [--root <dir>] [--dry]
        [--turns 4 --turn-max 20 --turn-min 3 --turn-skip 9,19,29,47 --seed 0]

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

--turns K: instead of the episodes as they were, K copies of each turned about the shoulder pan axis by an
angle drawn between --turn-min and --turn-max degrees either way: the block's start and heading are turned
about the axis, and the same angle is added to the pan command from the reach to the lift, blended in after
the arm moves off and out again during the carry, so that the episode still starts at rest and ends over
the bowl. The arm is the same about its pan axis, so the reach and the grasp are the demonstrated ones at a
new place; only the carry differs. A copy is kept if its replay delivers, the block starts inside the
detector's workspace and the overhead picture, clear of the bowl (0.13 m from its centre) and of the jaws
at rest (0.07 m). --turn-skip: source episodes not turned (those held out elsewhere, so that nothing made
from them is trained on). The trainer holds out every --val-every'th of these too: places no episode has.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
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


REST_JAWS = np.array([0.147, -0.006])       # midpoint of the jaw pads on the mat with the arm at the rest pose (sim_policy_eval.HOMES)


def pan_axis(sim):
    """-> where the shoulder pan axis meets the mat (x, y), and the turn of the arm about +z per rad of the pan joint (+1 or -1)"""
    jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, 'shoulder_pan'); pads = [sim.model.geom(n).id for n in ('fixed_pad', 'moving_pad')]
    q = np.array([0.0, -0.6, 0.6, 1.2, 1.6, 0.5]); sim.set_arm(q); anchor = sim.data.xanchor[jid][:2].copy(); p0 = sim.data.geom_xpos[pads].mean(0)[:2] - anchor
    q[0] += 0.2; sim.set_arm(q); p1 = sim.data.geom_xpos[pads].mean(0)[:2] - anchor
    d = (math.atan2(p1[1], p1[0]) - math.atan2(p0[1], p0[0])) / 0.2; assert abs(abs(d) - 1) < 0.01, d
    return anchor, float(np.sign(d))


def turn_weight(sim, S, A, block, max_velocity, max_lag):
    """How much of the turn each tick's pan command gets (0..1): from a plain replay, 0 until the arm moves off, 1 from
    the tick the jaws come within 6 cm of the block until it is lifted, back to 0 at 0.7 of the way to the bowl."""
    pads = [sim.model.geom(n).id for n in ('fixed_pad', 'moving_pad')]
    sim.reset(S[0], block[:2], block[2]); cmd = S[0].copy(); T = len(A); blk = np.zeros((T, 3)); mid = np.zeros((T, 2))
    for t in range(T):
        blk[t] = sim.block; mid[t] = sim.data.geom_xpos[pads].mean(0)[:2]
        cmd = cmd + np.clip(A[t] - cmd, -max_velocity / FPS, max_velocity / FPS) if max_velocity > 0 else A[t]
        if max_lag > 0:
            cmd = np.clip(cmd, sim.q - max_lag, sim.q + max_lag)
        sim.step(cmd)
    t = np.arange(T); move = int(np.argmax(np.abs(A - A[0]).max(1) > 0.1)); lift = int(np.argmax(blk[:, 2] > 0.03))
    nr = np.where((t > move) & (np.linalg.norm(mid - np.asarray(block[:2]), axis=1) < 0.06))[0]; near = int(nr[0]) if len(nr) and nr[0] < lift else (move + lift) // 2
    over = int(np.where((t > lift) & (np.linalg.norm(blk[:, :2] - BOWL, axis=1) < BOWL_R))[0][0])
    smooth = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0.0, 1.0))        # noqa: E731
    return smooth((t - move) / max(near - move, 1)) * (1 - smooth((t - lift) / max(0.7 * (over - lift), 1)))


def turned(A, block, deg, w, anchor, sign):
    """-> the commands and the block start (x, y, heading) of the episode turned by deg about the pan axis"""
    th = math.radians(deg); c, sn = math.cos(th), math.sin(th); r = np.asarray(block[:2]) - anchor
    A2 = A.copy(); A2[:, 0] += sign * th * w
    return A2, (float(anchor[0] + c * r[0] - sn * r[1]), float(anchor[1] + sn * r[0] + c * r[1]), float(block[2] + th))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('repo'); ap.add_argument('--look', default='bench')
    ap.add_argument('--max-velocity', type=float, default=1.5); ap.add_argument('--max-lag', type=float, default=0.2); ap.add_argument('--tail', type=float, default=1.0)
    ap.add_argument('--val', default='9,19,29,39', help='source episodes held out when the source was trained on'); ap.add_argument('--val-every', type=int, default=10)
    ap.add_argument('--episodes', default='all'); ap.add_argument('--root', default=''); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--turns', type=int, default=0, help='copies of each episode turned about the pan axis (0: the episodes as they were)')
    ap.add_argument('--turn-max', type=float, default=20.0); ap.add_argument('--turn-min', type=float, default=3.0)
    ap.add_argument('--turn-skip', default='9,19,29,47', help='source episodes not turned'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import hw_to_dataset_features
    src = LeRobotDataset(a.source); ep = np.array(src.hf_dataset['episode_index'])
    act = np.array(src.hf_dataset['action'], np.float64); st = np.array(src.hf_dataset['observation.state'], np.float64)
    task = src[0]['task']
    cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')); per = Perception(cam)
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
    jobs = []          # (source episode, block start, commands, turn in deg, at a held-out position)
    if a.turns <= 0:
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
        jobs = [(e, good[e], act[ep == e], 0.0, n in slots) for n, e in enumerate(order)]
    else:
        anchor, sign = pan_axis(sim); rng = np.random.default_rng(a.seed); skip = [int(v) for v in a.turn_skip.split(',') if v]
        print('%d of %d replays deliver. Pan axis at %.4f, %.4f; turning %d copies of each but source %s' % (len(good), len(eps), anchor[0], anchor[1], a.turns, skip))
        for e in sorted(good):
            if e in skip:
                continue
            S, A = st[ep == e], act[ep == e]; w = turn_weight(sim, S, A, good[e], a.max_velocity, a.max_lag); kept = []
            for _ in range(6 * a.turns):
                if len(kept) == a.turns:
                    break
                deg = float(rng.uniform(a.turn_min, a.turn_max) * rng.choice([-1.0, 1.0])); A2, b2 = turned(A, good[e], deg, w, anchor, sign)
                u, v = cam.project(np.array([b2[0], b2[1], 0.01]))
                if not (per.in_workspace(np.array([b2[0], b2[1], 0.0])) and 40 < u < 600 and 40 < v < 440 and np.linalg.norm(np.array(b2[:2]) - BOWL) > 0.13
                        and np.linalg.norm(np.array(b2[:2]) - REST_JAWS) > 0.07):
                    continue
                if replay(sim, look, S, A2, b2, a.max_velocity, a.max_lag, a.tail, False)[0]:
                    kept.append(deg); jobs.append((e, b2, A2, deg, False))
            print('source episode %2d: turned by %s deg' % (e, ' '.join('%+.1f' % d for d in kept)), flush=True)
        slots = [i for i in range(len(jobs)) if a.val_every > 0 and i % a.val_every == a.val_every - 1]
        jobs = [(e, b, A2, deg, n in slots) for n, (e, b, A2, deg, _) in enumerate(jobs)]
        print('%d turned episodes; held out by the trainer (every %dth): %d' % (len(jobs), a.val_every, len(slots)))
    if a.dry:
        return

    hw = {n: float for n in FEATURE_NAMES}; hw.update({c: (480, 640, 3) for c in CAMERAS})
    features = {**hw_to_dataset_features({n: float for n in FEATURE_NAMES}, 'action'), **hw_to_dataset_features(hw, 'observation')}
    ds = LeRobotDataset.create(a.repo, int(FPS), features, root=a.root or None, robot_type=src.meta.robot_type, use_videos=True, image_writer_threads=4)
    record = {'source': a.source, 'look': a.look, 'max_velocity': a.max_velocity, 'max_lag': a.max_lag, 'scene': 'scenes/so100_with_wrist_cam.xml', 'episodes': []}
    if a.turns > 0:
        record['turns'] = {'copies': a.turns, 'max_deg': a.turn_max, 'min_deg': a.turn_min, 'skipped_sources': a.turn_skip, 'seed': a.seed, 'pan_axis_xy': [round(float(v), 4) for v in anchor]}
    for n, (e, block, A, deg, slot) in enumerate(jobs):
        idx = np.where(ep == e)[0]
        ok, frames = replay(sim, look, st[idx], A, block, a.max_velocity, a.max_lag, a.tail, True)
        assert ok, 'the replay of source episode %d did not repeat' % e
        for q, pics, action in frames:
            ds.add_frame({**{'observation.images.' + c: pics[c] for c in CAMERAS}, 'observation.state': q, 'action': action, 'task': task})
        ds.save_episode(parallel_encoding=False)
        err = np.degrees(np.abs(np.array([f[0] for f in frames], np.float64) - st[idx])).mean(0)
        record['episodes'].append({'episode': n, 'source_episode': e, 'turn_deg': round(deg, 2), 'frames': len(frames), 'block_xy_yaw': [round(v, 4) for v in block], 'held_out_slot': slot,
                                   'mean_abs_state_difference_deg': [round(float(v), 2) for v in err]})
        print('episode %3d (source %2d, turned %+5.1f deg): %d frames, sim against real joint readings %s deg' % (n, e, deg, len(frames), np.round(err, 1)), flush=True)
    ds.stop_image_writer(); ds.finalize()
    (Path(ds.root) / 'meta' / 'sim_replay.json').write_text(json.dumps(record, indent=1))
    print('wrote %s: %d episodes, %d frames' % (ds.root, ds.meta.total_episodes, ds.meta.total_frames))


if __name__ == '__main__':
    main()
