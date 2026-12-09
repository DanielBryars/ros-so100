"""Check a sim twin dataset (tools/sim_replay_dataset.py) against the dataset it was replayed from, as stored:
what the trainer will read.

    python tools/analysis/sim_twin_check.py <twin repo_id> [--sheets 4] [--out outputs/sim_replay_ds]

Per twin episode: the same number of frames as its source episode, the actions equal to the source's, the
sim's joint readings against the real ones. For the first --sheets episodes and every held-out one a
contact sheet, real against sim, both cameras, at the same eight ticks, decoded from the stored videos.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools'))
from sim_replay import CAMERAS, FPS, JOINTS, sheet, to_bgr  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('twin'); ap.add_argument('--sheets', type=int, default=4); ap.add_argument('--out', default='outputs/sim_replay_ds')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    tw = LeRobotDataset(a.twin); rec = json.loads((Path(tw.root) / 'meta' / 'sim_replay.json').read_text()); src = LeRobotDataset(rec['source'])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    te = np.array(tw.hf_dataset['episode_index']); se = np.array(src.hf_dataset['episode_index'])
    ta = np.array(tw.hf_dataset['action']); sa = np.array(src.hf_dataset['action']); ts = np.array(tw.hf_dataset['observation.state']); ss = np.array(src.hf_dataset['observation.state'])
    print('%s: %d episodes, %d frames, %d fps; source %s' % (a.twin, tw.meta.total_episodes, tw.meta.total_frames, tw.fps, rec['source']))
    assert tw.meta.total_episodes == len(rec['episodes']) and tw.fps == src.fps
    worst = np.zeros(6); mean = []
    for r in rec['episodes']:
        ti = np.where(te == r['episode'])[0]; si = np.where(se == r['source_episode'])[0]
        assert len(ti) == len(si) == r['frames'], 'episode %d: %d frames against %d in the source' % (r['episode'], len(ti), len(si))
        assert np.array_equal(ta[ti], sa[si]), 'episode %d: actions differ from the source' % r['episode']
        d = np.degrees(np.abs(ts[ti] - ss[si])); worst = np.maximum(worst, d.max(0)); mean.append(d.mean(0))
        if r['episode'] < a.sheets or r['held_out_slot']:
            ks = np.linspace(0, len(ti) - 1, 8).round().astype(int); rows = []
            for c in CAMERAS:
                for ds, idx in ((src, si), (tw, ti)):
                    ims = [to_bgr(ds[int(idx[k])]['observation.images.' + c]) for k in ks]
                    for im, k in zip(ims, ks):
                        cv2.putText(im, 't=%.1fs' % (k / FPS), (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    rows.append(ims)
            p = out / ('twin_ep%02d_source%02d.png' % (r['episode'], r['source_episode']))
            sheet(rows, ['real overhead', 'sim overhead', 'real wrist', 'sim wrist'], p); print('wrote', p)
    mean = np.array(mean)
    print('frames and actions equal to the source in all %d episodes' % len(rec['episodes']))
    print('sim against real joint readings, deg (%s):' % ', '.join(JOINTS))
    print('  mean over all frames  %s' % np.round(mean.mean(0), 2)); print('  worst episode mean    %s' % np.round(mean.max(0), 2)); print('  worst single frame    %s' % np.round(worst, 1))
    held = [(r['episode'], r['source_episode']) for r in rec['episodes'] if r['held_out_slot']]
    print('held-out positions (twin episode, source episode): %s' % held)
    st = json.loads((Path(tw.root) / 'meta' / 'stats.json').read_text()); st0 = json.loads((Path(src.root) / 'meta' / 'stats.json').read_text())
    for k in ('observation.state', 'action'):
        print('%s mean  twin %s\n%s       source %s' % (k, np.round(st[k]['mean'], 3), ' ' * len(k), np.round(st0[k]['mean'], 3)))
    for c in CAMERAS:
        k = 'observation.images.' + c
        print('%s mean rgb  twin %s  source %s' % (c, np.round(np.array(st[k]['mean']).ravel(), 3), np.round(np.array(st0[k]['mean']).ravel(), 3)))


if __name__ == '__main__':
    main()
