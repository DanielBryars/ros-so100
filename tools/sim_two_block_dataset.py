"""Give the episodes of sim-replay datasets a second block: two-block demonstrations out of the one-block ones.

    <python with mujoco + lerobot> tools/sim_two_block_dataset.py <sim repo_id> [<sim repo_id> ...] [--suffix _two]
        [--look bench] [--max-velocity 1.5 --max-lag 0.2] [--val-every 10] [--seed 0] [--rounds 60] [--root <dir>] [--dry]

The sources are datasets made by tools/sim_replay_dataset.py (they carry meta/sim_replay.json). Each episode is
replayed as it was recorded (its own commands from its own first joint state, its block where the record says) in
the scene with a second, identical block (sim_replay.Sim(blocks=2)), and stored with the two-block pictures as
episode n of <repo><suffix>: same order, same commands, same block picked. So the episodes the trainer holds out
and the block places of tools/training/block_xy.py stay what they were.

Where the second block lies. The episodes are paired, and each gets its partner's block as the second one, at the
partner's place and heading. A pair is kept only if in both replays the picked block ends in the bowl and the other
block is left alone (moved under 2 mm and turned under 2 deg). Every scene is then in the set twice, the same two
blocks at the same two places, once with each of them picked: nothing in the first picture says which block is
meant, and the same is true of where the second block may lie relative to the first (a block the arm would sweep
on its way is never the other one in either direction). Pairs are drawn at random (--seed) among the trained
episodes and, apart from them, among the held-out ones (every --val-every'th of each dataset), again and again
among those still without a partner (--rounds). Two episodes left over that cannot be each other's partner are
exchanged into a pair already made (u-v and x-y become u-x and v-y) where that gives two good pairs; an episode
still left over gets a block of an episode of its group as second block one way only (recorded as mirror: false).

The record gives each block start to 0.1 mm and 0.0001 rad. A few demonstrations hold the block so narrowly that
this rounding decides whether the replay delivers (real episode 21: from the detector's own reading it repeats to
0.0 deg, from the rounded one it drops the block). An episode that does not deliver from its recorded start with
the second block out of the way is started within the rounding instead, at the first of up to 200 draws that
delivers (recorded as block_start_used).

meta/sim_replay.json of the new dataset: the source's record, and per episode the second block's start, the
partner, how far the second block moved and how far the joints of this replay are from the one-block recording.
--dry: pair and report, write nothing.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from sim_replay import Sim, CAMERAS, FPS, BOWL, BOWL_R, JOINTS  # noqa: E402
from sim_look import Look  # noqa: E402

FEATURE_NAMES = [j + '.pos' for j in JOINTS]          # so100_lerobot/units.py


def replay(sim, look, ep, second, max_velocity, max_lag, tail, render):
    """One episode with the second block at `second` (x, y, yaw).
    -> picked block delivered?, second block's largest move (m) and turn (rad), largest joint difference from the
    one-block recording (rad), [(state, {camera: picture}, action)] (pictures only if render)"""
    S, A, block = ep['S'], ep['A'], ep['block']
    sim.reset(S[0], block[:2], block[2], block2=second); cmd = S[0].copy(); frames = []; p0 = sim.block2; moved = 0.0; turned = 0.0; off = 0.0
    for t in range(len(A)):
        q = sim.q; off = max(off, float(np.abs(q - S[t]).max()))
        frames.append((q.astype(np.float32), {c: look.render(sim, c) for c in CAMERAS} if render else None, A[t].astype(np.float32)))
        cmd = cmd + np.clip(A[t] - cmd, -max_velocity / FPS, max_velocity / FPS) if max_velocity > 0 else A[t]
        if max_lag > 0:
            cmd = np.clip(cmd, sim.q - max_lag, sim.q + max_lag)
        sim.step(cmd)
        moved = max(moved, float(np.linalg.norm(sim.block2 - p0))); turned = max(turned, abs(math.remainder(sim.block2_yaw() - second[2], 2 * math.pi)))
    for _ in range(int(tail * FPS)):
        sim.step(cmd)
    moved = max(moved, float(np.linalg.norm(sim.block2 - p0))); turned = max(turned, abs(math.remainder(sim.block2_yaw() - second[2], 2 * math.pi)))
    b = sim.block
    return bool(np.linalg.norm(b[:2] - BOWL) < BOWL_R and b[2] < 0.06), moved, turned, off, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources', nargs='+'); ap.add_argument('--suffix', default='_two'); ap.add_argument('--look', default='bench')
    ap.add_argument('--max-velocity', type=float, default=1.5); ap.add_argument('--max-lag', type=float, default=0.2); ap.add_argument('--tail', type=float, default=1.0)
    ap.add_argument('--val-every', type=int, default=10); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--still-mm', type=float, default=2.0); ap.add_argument('--still-deg', type=float, default=2.0)
    ap.add_argument('--root', default='', help='directory to write the new datasets under (default: the LeRobot cache)'); ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import hw_to_dataset_features
    look = Look(a.look); sim = Sim(blocks=2); look.apply_model(sim.model)

    E = []; srcs = []
    for k, repo in enumerate(a.sources):
        ds = LeRobotDataset(repo); rec = json.loads((Path(ds.root) / 'meta' / 'sim_replay.json').read_text())
        assert (rec['look'], rec['max_velocity'], rec['max_lag']) == (a.look, a.max_velocity, a.max_lag), 'the source was made with other options: %s' % {x: rec[x] for x in ('look', 'max_velocity', 'max_lag')}
        ep = np.array(ds.hf_dataset['episode_index']); act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
        srcs.append({'repo': repo, 'rec': rec, 'task': ds[0]['task'], 'robot_type': ds.meta.robot_type})
        for r in rec['episodes']:
            n = r['episode']; idx = np.where(ep == n)[0]; assert len(idx) == r['frames']
            E.append({'k': k, 'n': n, 'S': st[idx], 'A': act[idx], 'block': tuple(float(v) for v in r['block_xy_yaw']), 'held': a.val_every > 0 and n % a.val_every == a.val_every - 1, 'rec': r})
        print('%s: %d episodes' % (repo, len(rec['episodes'])), flush=True)

    rng = np.random.default_rng(a.seed); away = (0.6, 0.6, 0.0)          # off the mat and out of both pictures
    for e in E:
        ok, _, _, off, _ = replay(sim, look, e, away, a.max_velocity, a.max_lag, a.tail, False); e['alone_off'] = off
        if not ok:
            for _ in range(200):
                b = tuple(v + rng.uniform(-5e-5, 5e-5) for v in e['rec']['block_xy_yaw'])
                ok, _, _, off, _ = replay(sim, look, dict(e, block=b), away, a.max_velocity, a.max_lag, a.tail, False)
                if ok:
                    e['block'] = b; e['moved_start'] = True; e['alone_off'] = off
                    break
            print('  %s episode %d (source %d) does not deliver from its recorded start: %s' % (a.sources[e['k']], e['n'], e['rec']['source_episode'],
                  'started at %.5f, %.5f, %.5f instead' % b if ok else 'nor from 200 starts within the rounding'), flush=True)
            assert ok
    offs = np.degrees([e['alone_off'] for e in E])
    print('alone (second block out of the way), joints against the recording, largest per episode (deg): median %.2f, 90 %% under %.2f, over 1 deg in %d episodes' % (
        np.median(offs), np.percentile(offs, 90), int((offs > 1).sum())), flush=True)

    cache = {}

    def clean(i, j):
        """Episode i with episode j's block as the second one: delivered, and the second block left alone?"""
        if (i, j) not in cache:
            if math.dist(E[i]['block'][:2], E[j]['block'][:2]) < 0.075:        # the two blocks could overlap
                cache[(i, j)] = (False, None)
            else:
                ok, moved, turned, off, _ = replay(sim, look, E[i], E[j]['block'], a.max_velocity, a.max_lag, a.tail, False)
                cache[(i, j)] = (ok and 1000 * moved < a.still_mm and math.degrees(turned) < a.still_deg, (ok, moved, turned, off))
        return cache[(i, j)][0]

    partner = {}; mirror = {}
    for held in (False, True):
        todo = [i for i, e in enumerate(E) if e['held'] == held]; group = list(todo)
        for r in range(a.rounds):
            order = [todo[i] for i in rng.permutation(len(todo))]; left = order[2 * (len(order) // 2):]
            for u, v in zip(order[0::2], order[1::2]):
                if clean(u, v) and clean(v, u):
                    partner[u] = v; partner[v] = u; mirror[u] = mirror[v] = True
                else:
                    left += [u, v]
            todo = left
            if len(todo) < 2:
                break
        while len(todo) >= 2:          # exchange two left-over episodes into a pair already made
            u, v = todo[0], todo[1]
            for x in [g for g in group if g in partner and mirror.get(g) and g not in todo]:
                y = partner[x]
                if clean(u, x) and clean(x, u) and clean(v, y) and clean(y, v):
                    partner.update({u: x, x: u, v: y, y: v}); mirror[u] = mirror[v] = True; todo = todo[2:]
                    break
            else:
                break
        print('%s episodes: %d, in mirrored pairs %d, left over %d after %d rounds' % ('held-out' if held else 'trained', len(group), len(group) - len(todo), len(todo), r + 1), flush=True)
        for u in todo:
            for v in [group[i] for i in rng.permutation(len(group))]:
                if v != u and clean(u, v):
                    partner[u] = v; mirror[u] = False
                    break
            else:
                sys.exit('no second block found for %s episode %d' % (a.sources[E[u]['k']], E[u]['n']))
            print('  %s episode %d: second block from episode %d of %s, one way only' % (a.sources[E[u]['k']], E[u]['n'], E[v]['n'], a.sources[E[v]['k']]), flush=True)
    sep = np.array([1000 * math.dist(E[u]['block'][:2], E[v]['block'][:2]) for u, v in partner.items()])
    print('replays tried: %d. Blocks apart, centre to centre (mm): least %.0f, quartiles %.0f %.0f %.0f, most %.0f' % (
        sum(v[1] is not None for v in cache.values()), sep.min(), *np.percentile(sep, [25, 50, 75]), sep.max()))
    tried = [(k, v[1]) for k, v in cache.items() if v[1] is not None]
    print('of them: not delivered %d, second block moved %d' % (sum(not v[0] for _, v in tried), sum(v[0] and not cache[k][0] for k, v in tried)))
    if a.dry:
        return

    hw = {n: float for n in FEATURE_NAMES}; hw.update({c: (480, 640, 3) for c in CAMERAS})
    features = {**hw_to_dataset_features({n: float for n in FEATURE_NAMES}, 'action'), **hw_to_dataset_features(hw, 'observation')}
    for k, src in enumerate(srcs):
        repo = src['repo'] + a.suffix
        ds = LeRobotDataset.create(repo, int(FPS), features, root=str(Path(a.root) / repo) if a.root else None, robot_type=src['robot_type'], use_videos=True, image_writer_threads=4)
        record = {x: v for x, v in src['rec'].items() if x != 'episodes'}
        record['two_blocks'] = {'from': src['repo'], 'with': a.sources, 'seed': a.seed, 'val_every': a.val_every, 'still_mm': a.still_mm, 'still_deg': a.still_deg,
                                'what': "each episode replayed with a second block at its partner episode's block start; mirror: the partner has this episode's block as its second one"}
        record['episodes'] = []
        for i, e in enumerate(E):
            if e['k'] != k:
                continue
            j = partner[i]; ok, moved, turned, off, frames = replay(sim, look, e, E[j]['block'], a.max_velocity, a.max_lag, a.tail, True)
            assert ok and 1000 * moved < a.still_mm and math.degrees(turned) < a.still_deg, 'the replay of %s episode %d did not repeat' % (src['repo'], e['n'])
            for q, pics, action in frames:
                ds.add_frame({**{'observation.images.' + c: pics[c] for c in CAMERAS}, 'observation.state': q, 'action': action, 'task': src['task']})
            ds.save_episode(parallel_encoding=False)
            record['episodes'].append({**e['rec'], 'second_block_xy_yaw': [round(v, 4) for v in E[j]['block']], 'partner': {'repo': a.sources[E[j]['k']] + a.suffix, 'episode': E[j]['n']},
                                       'mirror': mirror[i], 'second_block_moved_mm': round(1000 * moved, 2), 'max_state_difference_from_one_block_deg': round(math.degrees(off), 2),
                                       **({'block_start_used': [round(v, 6) for v in e['block']]} if e.get('moved_start') else {})})
            print('%s episode %3d: second block at %.3f, %.3f (episode %d of %s%s), moved %.2f mm; joints within %.2f deg of the one-block recording' % (
                repo, e['n'], E[j]['block'][0], E[j]['block'][1], E[j]['n'], a.sources[E[j]['k']], '' if mirror[i] else ', one way', 1000 * moved, math.degrees(off)), flush=True)
        ds.stop_image_writer(); ds.finalize()
        (Path(ds.root) / 'meta' / 'sim_replay.json').write_text(json.dumps(record, indent=1))
        print('wrote %s: %d episodes, %d frames' % (ds.root, ds.meta.total_episodes, ds.meta.total_frames), flush=True)


if __name__ == '__main__':
    main()
