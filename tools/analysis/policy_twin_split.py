"""Results of tools/sim_policy_eval.py at the demonstrated places, split by what a policy trained on a sim twin
dataset (tools/sim_replay_dataset.py) has seen of each place in the sim.

    python tools/analysis/policy_twin_split.py <twin repo_id> <name>=<csv> [<name>=<csv> ...]

<csv>: sim_policy_eval.py --starts <the twin's source repo> --csv. Each trial's start is matched by position to
a twin episode's block start (within 1 mm). Groups: places whose twin episode is trained on; places whose twin episode
stands at a held-out position; places whose replay did not deliver, so that the twin set has no episode there.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    tw = LeRobotDataset(sys.argv[1]); rec = json.loads((Path(tw.root) / 'meta' / 'sim_replay.json').read_text())
    at = np.array([r['block_xy_yaw'][:2] for r in rec['episodes']]); kind = ['held out in the sim' if r['held_out_slot'] else 'trained on in the sim' for r in rec['episodes']]
    groups = ['trained on in the sim', 'held out in the sim', 'no twin episode']
    print('%-28s %-24s %s' % ('run', 'places', 'in the bowl / lifted / touched'))
    for spec in sys.argv[2:]:
        name, path = spec.split('=', 1); rows = list(csv.DictReader(open(path))); tally = {g: [0, 0, 0, 0] for g in groups}
        for r in rows:
            d = np.linalg.norm(at - [float(r['x0']), float(r['y0'])], axis=1); g = kind[int(d.argmin())] if d.min() < 0.001 else 'no twin episode'
            lifted = float(r['max_z']) > 0.03; t = tally[g]
            t[0] += 1; t[1] += int(r['success']); t[2] += lifted; t[3] += lifted or float(r['moved']) > 0.005
        tot = np.sum([tally[g] for g in groups], 0)
        print('%-28s %-24s %2d of %2d / %2d / %2d' % (name, 'all', tot[1], tot[0], tot[2], tot[3]))
        for g in groups:
            t = tally[g]; print('%-28s %-24s %2d of %2d / %2d / %2d' % ('', g, t[1], t[0], t[2], t[3]))


if __name__ == '__main__':
    main()
