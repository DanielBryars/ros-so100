"""What the arm does over a trial, condition by condition: the jaws' height over the mat and their distance
from where the block started, every trial as a thin line and the median as a thick one.

    python tools/analysis/policy_timeline.py --out fig.png --title "..." [--subtitle "..."]
        --panel "<heading>=<traj.npz>" --panel ...

<traj.npz>: tools/sim_policy_eval.py --traj. The jaws: the midpoint of the model's two jaw pads.
Each panel's heading gets the run's count of blocks delivered and lifted (above 3 cm at some moment).
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID, BLUE = '#191919', '#666666', '#e7e7e7', '#257de0'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default=''); ap.add_argument('--subtitle', default='')
    a = ap.parse_args()
    n = len(a.panel); fig, axes = plt.subplots(3, n, figsize=(3.3 * n, 8.2), dpi=120, sharex=True, sharey='row', squeeze=False)
    rows = [('jaws\' height over the mat (mm)', (0, 200)), ('jaws to where the block started (mm)', (0, 330)), ('gripper reading (rad)', (-0.3, 1.3))]
    for c, spec in enumerate(a.panel):
        head, path = spec.split('=', 1); d = np.load(path); T = d['traj'].astype(float); t = np.arange(T.shape[1]) / 30.0
        blk, pad = T[:, :, 12:16], T[:, :, 16:19]
        Y = [1000 * pad[:, :, 2], 1000 * np.linalg.norm(pad[:, :, :2] - blk[:, :1, :2], axis=2), T[:, :, 5]]
        lifted = (blk[:, :, 2].max(1) > 0.03).sum()
        for r, (ylabel, ylim) in enumerate(rows):
            ax = axes[r, c]
            ax.plot(t, Y[r].T, color=BLUE, lw=0.6, alpha=0.25, zorder=3); ax.plot(t, np.median(Y[r], 0), color='#0e3d7e', lw=2.0, zorder=4)
            if r == 1:
                ax.axhspan(0, 15, color='#f1f1f1', zorder=1)
            ax.set_ylim(*ylim); ax.set_xlim(0, t[-1]); ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
            for name, sp in ax.spines.items():
                sp.set_visible(name in ('left', 'bottom')); sp.set_color('#c2c2c2')
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
            if r == 0:
                ax.set_title('%s\n%d of %d in the bowl, %d lifted' % (head, int(d['success'].sum()), len(T), lifted), loc='left', fontsize=9.5, color=INK, pad=6, linespacing=1.4)
            if r == len(rows) - 1:
                ax.set_xlabel('time (s)', fontsize=8.5, color=INK2)
    fig.text(0.008, 0.008, 'Thin lines: the trials. Thick line: their median at each tick. Grey band: within 15 mm of where the block\'s centre started.', ha='left', fontsize=8, color=INK2)
    h = fig.get_figheight(); sub = a.subtitle.replace('\\n', '\n'); fig.text(0.008, 1 - 0.12 / h, a.title, ha='left', va='top', fontsize=13, color=INK)
    if sub:
        fig.text(0.008, 1 - 0.40 / h, sub, ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.02, 1, 1 - (0.5 + 0.2 * (sub.count('\n') + 1 if sub else 0)) / h)); fig.savefig(a.out, facecolor='white'); print('wrote', a.out)


if __name__ == '__main__':
    main()
