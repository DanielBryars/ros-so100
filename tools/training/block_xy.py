"""Where the block lies at the start of every episode: the table behind the coordinate token (train_act.py --coord).

    <python with mujoco + lerobot + cv2> tools/training/block_xy.py <repo_id> [<repo_id> ...]

Writes or updates tools/training/block_xy.json: {repo_id: {'source': ..., 'xy': {episode: [x, y]}}}, metres
on the mat in the arm's frame. The file travels with the trainer (Modal ships this directory), so the
datasets themselves are not touched. Also per episode: 'uv', the pixel of that place in the overhead
picture (640 x 480, the registered camera; where train_act.py --marker draws), and for a two-block set
(tools/sim_two_block_dataset.py) 'second_xy', where the other block lies (train_act.py --language: which
of the two is on the left).

A dataset made by tools/sim_replay_dataset.py has the simulator's own block start in meta/sim_replay.json.
Any other dataset gets the overhead detector's reading of each episode's first frame
(so100_expert.perception, as sim_replay_dataset.py and sim_policy_eval.py --starts read it): the same
reading the real arm's evaluation takes before a trial. For a sim twin set the two are compared: the twin
of a real episode must start where the detector saw that episode's block.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
OUT = Path(__file__).with_name('block_xy.json')


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from sim_replay import to_bgr
    from so100_expert.perception import Perception, Camera
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    from act_io import MARKER
    cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')); per = Perception(cam)
    for repo in sys.argv[1:]:
        ds = LeRobotDataset(repo); rec = Path(ds.root) / 'meta' / 'sim_replay.json'
        if rec.exists():
            r = json.loads(rec.read_text())
            xy = {str(e['episode']): [float(v) for v in e['block_xy_yaw'][:2]] for e in r['episodes']}
            table[repo] = {'source': 'meta/sim_replay.json: where the simulator put the block (source %s)' % r['source'], 'xy': xy}
            second = {str(e['episode']): [float(v) for v in e['second_block_xy_yaw'][:2]] for e in r['episodes'] if e.get('second_block_xy_yaw')}
            if second:
                table[repo]['second_xy'] = second
            src = table.get(r['source'], {}).get('xy')
            if src and not r.get('turns'):
                d = [1000 * np.hypot(*(np.array(xy[str(e['episode'])]) - src[str(e['source_episode'])])) for e in r['episodes']]
                print('%s: twins against the detector on their source episodes: %.1f mm at most' % (repo, max(d)))
        else:
            ep = np.array(ds.hf_dataset['episode_index']); xy = {}
            for e in np.unique(ep):
                im = to_bgr(ds[int(np.where(ep == e)[0][0])]['observation.images.overhead_cam'])
                bowl = per.find_bowl(im); b = per.find_block(im, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
                if b is None:
                    sys.exit('%s episode %d: no block in the first frame' % (repo, e))
                xy[str(int(e))] = [round(float(b.xy[0]), 4), round(float(b.xy[1]), 4)]
            table[repo] = {'source': 'overhead detector (so100_expert.perception) on the first frame of each episode', 'xy': xy}
        table[repo]['uv'] = {e: [round(float(v), 1) for v in cam.project(np.array([x, y, MARKER['z']]))] for e, (x, y) in table[repo]['xy'].items()}
        a = np.array(list(table[repo]['xy'].values()))
        print('%s: %d episodes, x %.3f to %.3f, y %.3f to %.3f' % (repo, len(a), a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()))
    OUT.write_text(json.dumps(table, indent=1) + '\n', newline='\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
