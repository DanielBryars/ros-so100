"""Check a sim twin dataset (tools/sim_replay_dataset.py) against the dataset it was replayed from, as stored:
what the trainer will read.

    python tools/analysis/sim_twin_check.py <twin repo_id> [--sheets 4] [--out outputs/sim_replay_ds]

Per twin episode: the same number of frames as its source episode, the actions equal to the source's, the
sim's joint readings against the real ones. For the first --sheets episodes and every held-out one a
contact sheet, real against sim, both cameras, at the same eight ticks, decoded from the stored videos.
A set of turned copies (--turns): the actions equal to the source's but for the pan command, which may
differ by no more than the episode's turn; sheets for the first --sheets episodes only, and a map of
where the blocks start (<out>/<name>_starts.png) against the source's.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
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
        turn = abs(r.get('turn_deg', 0.0))
        assert np.array_equal(ta[ti][:, 1:], sa[si][:, 1:]), 'episode %d: actions differ from the source' % r['episode']
        off = np.degrees(np.abs(ta[ti][:, 0] - sa[si][:, 0])); assert off.max() <= turn + 0.01 and off[0] < 1e-3 and off[-1] < 1e-3, 'episode %d: pan command off by %.2f deg (turn %.2f)' % (r['episode'], off.max(), turn)
        d = np.degrees(np.abs(ts[ti] - ss[si])); d[:, 0] = np.maximum(d[:, 0] - off, 0.0) if turn else d[:, 0]; worst = np.maximum(worst, d.max(0)); mean.append(d.mean(0))
        if r['episode'] < a.sheets or (r['held_out_slot'] and 'turns' not in rec):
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
    print('frames and actions equal to the source in all %d episodes%s' % (len(rec['episodes']), ' (pan command within each episode\'s turn; pan readings below are net of it)' if 'turns' in rec else ''))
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
    if 'turns' in rec:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        B = np.array([r['block_xy_yaw'] for r in rec['episodes']]); H = np.array([r['held_out_slot'] for r in rec['episodes']]); T = np.array([r['turn_deg'] for r in rec['episodes']])
        from so100_expert.perception import Perception, Camera
        per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))); S0 = []
        for e in sorted(set(int(v) for v in se)):
            im = to_bgr(src[int(np.where(se == e)[0][0])]['observation.images.overhead_cam']); bowl = per.find_bowl(im); b = per.find_block(im, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
            S0.append([b.xy[0], b.xy[1], b.yaw])
        S0 = np.array(S0); fig, ax = plt.subplots(figsize=(8.4, 5.6), dpi=120); L = 0.032
        def bars(P, color, lw, z, label):
            for i, (x, y, w) in enumerate(P):
                ax.plot([y - L * np.sin(w), y + L * np.sin(w)], [x - L * np.cos(w), x + L * np.cos(w)], color=color, lw=lw, solid_capstyle='round', zorder=z, label=label if i == 0 else None)
        bars(B[~H], '#84b9f3', 1.6, 2, 'turned copy, trained on (%d)' % (~H).sum()); bars(B[H], '#f47230', 2.0, 3, 'turned copy at a held-out position (%d)' % H.sum()); bars(S0, '#191919', 2.2, 4, 'where the block lay in the %d real episodes' % len(S0))
        ax.add_patch(plt.Circle((-0.168, 0.262), 0.08, fc='#f1f1f1', ec='#c2c2c2', zorder=1)); ax.text(-0.168, 0.262, 'bowl', ha='center', va='center', fontsize=9, color='#666666')
        ax.set_xlim(-0.30, 0.32); ax.set_ylim(0.40, 0.02); ax.set_aspect('equal'); ax.grid(color='#e7e7e7', lw=0.6); ax.set_axisbelow(True); ax.tick_params(colors='#666666', labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_color('#c2c2c2')
        ax.set_xlabel('y (m), to the right in the overhead picture', fontsize=8.5, color='#666666'); ax.set_ylabel('x (m), away from the base', fontsize=8.5, color='#666666')
        ax.plot([rec['turns']['pan_axis_xy'][1]], [rec['turns']['pan_axis_xy'][0]], marker='+', color='#666666', ms=9, zorder=5); ax.annotate('pan axis', (rec['turns']['pan_axis_xy'][1], rec['turns']['pan_axis_xy'][0]), xytext=(6, -3), textcoords='offset points', fontsize=8, color='#666666')
        fig.text(0.012, 0.975, 'Turning each demonstration about the pan axis puts sim episodes at %d new block places' % len(B), ha='left', va='top', fontsize=12, color='#191919')
        fig.text(0.012, 0.925, 'Each bar is one block start at its length and heading. Turns of %.0f to %.0f deg either way; %s.' % (rec['turns']['min_deg'], rec['turns']['max_deg'], a.twin.split('/')[-1]), ha='left', va='top', fontsize=8.5, color='#666666')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False, fontsize=8.5); fig.tight_layout(rect=(0, 0, 1, 0.9))
        p = out / (a.twin.split('/')[-1] + '_starts.png'); fig.savefig(p, facecolor='white'); print('wrote', p)
        print('turns: %d episodes, |turn| %.1f to %.1f deg, median %.1f; block x %.3f to %.3f, y %.3f to %.3f' % (len(T), np.abs(T).min(), np.abs(T).max(), np.median(np.abs(T)), B[:, 0].min(), B[:, 0].max(), B[:, 1].min(), B[:, 1].max()))


if __name__ == '__main__':
    main()
