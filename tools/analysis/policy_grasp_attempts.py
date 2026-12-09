"""Where are the jaws when a policy closes them in the sim, against where the model's jaws stand at the
demonstrations' real grasps?

    python tools/analysis/policy_grasp_attempts.py <traj.npz> [--demos <repo_id> --demo-starts demo_exact.csv]
        [--csv out.csv] [--plot out.png --title "..." --subtitle "..."]

<traj.npz>: tools/sim_policy_eval.py --traj (per trial and tick: joints as read, command sent, block
x y z yaw, midpoint of the two jaw pads). A grasp attempt: the gripper has been open (reading above 0.4)
and its command then falls below 0.35 (counted when away from the bowl and from where the arm started); it is measured at the tick the reading has come down to 0.35 (the
model's pads hold the 32 mm block at 0.31), or the tick the jaws stop on something wider. At that tick: the height of the pad midpoint over the mat, where it is in the block's frame
(along the long side, across it), the angle of the line from pad to pad against the block's short side
(0: the jaws close across the 32 mm, as they must; 90: along the 64 mm), and where the command has the
jaws (is the arm behind its command, or was it sent there?).
--demos: the same, by the same rule, for the model set to the real arm's joint readings in the
demonstrations, block where --demo-starts has it (the CSV of
sim_policy_eval.py --starts <repo_id> --csv, one row per episode in order). The real arm stands lower
than the model at the same readings (docs/experiments.md E17 to E19): the heights are the model's, not
the real pads'.
--plot: the mat as the overhead camera sees it, one panel for the demonstrations and one for the
policy: every block start with a line to where the jaws stopped closing the first time.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'tools' / 'training'))
from sim_replay import Sim, BOWL  # noqa: E402

KINDS = ['in the bowl', 'lifted, not delivered', 'moved, not lifted', 'not touched']
OPEN, MEET = 0.4, 0.35
COLS = ['trial', 'outcome', 'heading_deg', 'x0', 'y0', 'attempts', 't_s', 'gripper_reading', 'pad_z', 'along', 'across', 'jaw_line_deg', 'miss_x', 'miss_y', 'command_miss', 'command_pad_z', 'lag_deg']


def fold(deg):
    return np.abs(((np.asarray(deg, float) + 90) % 180) - 90)


class Jaws:
    def __init__(self):
        self.sim = Sim(); self.pads = [self.sim.model.geom(n).id for n in ('fixed_pad', 'moving_pad')]

    def mid(self, q):
        self.sim.set_arm(q); return self.sim.data.geom_xpos[self.pads].mean(0).copy()

    def at(self, q, block_xy, block_yaw):
        """-> pad midpoint height (m), offset along and across the block (m), jaw line against the block's
        short side (deg, 0..90), pad midpoint minus block centre in the world (x, y)"""
        self.sim.set_arm(q); p = self.sim.data.geom_xpos[self.pads].copy(); mid = p.mean(0)
        c, s = math.cos(block_yaw), math.sin(block_yaw); miss = mid[:2] - np.asarray(block_xy)
        off = np.array([[c, s], [-s, c]]) @ miss
        line = math.degrees(math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0])) - (math.degrees(block_yaw) + 90)
        return [float(mid[2]), float(off[0]), float(off[1]), float(fold(line)), float(miss[0]), float(miss[1])]


def attempts(q5, c5):
    """for every time the gripper command c5 falls below MEET after the reading q5 has been above OPEN: the
    tick the reading comes down to MEET, or the tick the jaws stop before that (on something wider)"""
    out = []; armed = False; n = len(q5)
    for t in range(n):
        if q5[t] > OPEN:
            armed = True
        if armed and c5[t] < MEET:
            armed = False; u = t
            while u < min(t + 45, n - 3) and q5[u] >= MEET and not (q5[u] < q5[t] - 0.05 and abs(q5[u + 1] - q5[u]) < 0.004 and abs(q5[u + 2] - q5[u + 1]) < 0.004):
                u += 1
            out.append(u)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('traj'); ap.add_argument('--demos', default=''); ap.add_argument('--demo-starts', default='')
    ap.add_argument('--csv', default=''); ap.add_argument('--plot', default=''); ap.add_argument('--title', default=''); ap.add_argument('--subtitle', default='')
    a = ap.parse_args()
    d = np.load(a.traj); T = d['traj'].astype(float); jaws = Jaws(); rows = []
    for n, tr in enumerate(T):
        q, drv, blk = tr[:, :6], tr[:, 6:12], tr[:, 12:16]
        maxz = blk[:, 2].max(); moved = float(np.linalg.norm(blk[-1, :2] - blk[0, :2]))
        kind = 0 if d['success'][n] else (1 if maxz > 0.03 else (2 if moved > 0.005 else 3))
        ts = attempts(q[:, 5], drv[:, 5]); pad = tr[:, 16:19]
        count = sum(np.linalg.norm(pad[t, :2] - BOWL) > 0.12 and np.linalg.norm(pad[t] - pad[0]) > 0.06 for t in ts)      # not the closing after a release, nor back at rest
        head = [n + 1, kind, math.degrees(blk[0, 3]), blk[0, 0], blk[0, 1], count]
        if not ts:
            rows.append(head + [np.nan] * 11); continue
        t = ts[0]; g = jaws.at(q[t], blk[t, :2], blk[t, 3]); c = jaws.mid(drv[t])
        rows.append(head + [t / 30.0, q[t, 5]] + g + [float(np.linalg.norm(c[:2] - blk[t, :2])), float(c[2]), math.degrees(np.abs(drv[t, :5] - q[t, :5]).max())])
    R = np.array(rows, float)
    print('trial  outcome                heading  attempts | first: at (s)  reading  pad height mm  along  across  jaw line deg | horizontal miss mm, where the command has the jaws: miss, height | lag deg')
    for r in R:
        print('%4d   %-22s %6.0f  %6d   | %s' % (r[0], KINDS[int(r[1])], r[2], r[5], 'none' if np.isnan(r[6]) else '%5.1f  %7.2f  %9.1f  %7.1f  %6.1f  %7.0f      | %6.1f   %6.1f  %6.1f | %4.1f' % (
            r[6], r[7], 1000 * r[8], 1000 * r[9], 1000 * r[10], r[11], 1000 * math.hypot(r[12], r[13]), 1000 * r[14], 1000 * r[15], r[16])))
    ref = None
    if a.demos:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from sim_gap import grasp_release
        ds = LeRobotDataset(a.demos); ep = np.array(ds.hf_dataset['episode_index'])
        act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
        starts = [(float(r['x0']), float(r['y0']), math.radians(float(r['yaw_deg']))) for r in csv.DictReader(open(a.demo_starts))]
        ref = []; late = []
        for i, e in enumerate(np.unique(ep)):
            idx = np.where(ep == e)[0]; held, _ = grasp_release(act[idx], st[idx]); ts = attempts(st[idx][:, 5], act[idx][:, 5])
            if not ts or i >= len(starts):
                continue
            tg = ts[0]; late.append((held - tg) if held is not None else np.nan)
            s, c = st[idx][tg], jaws.mid(act[idx][tg]); x, y, w = starts[i]
            moving = np.where(np.abs(st[idx][:, :5] - st[idx][0, :5]).max(1) > 0.1)[0]
            ref.append([e, -1, math.degrees(w), x, y, 1, tg / 30.0, s[5]] + jaws.at(s, (x, y), w) + [float(np.linalg.norm(c[:2] - np.array([x, y]))), float(c[2]),
                       math.degrees(np.abs(act[idx][tg, :5] - s[:5]).max()), (tg - moving[0]) / 30.0 if len(moving) else np.nan])
        ref = np.array(ref)
        print('\ndemonstrations: the real jaws had stopped on the block a median %.0f ticks after this rule\'s tick (%.0f to %.0f)' % (np.nanmedian(late), np.nanmin(late), np.nanmax(late)))

    def line(label, x, reach=None):
        ok = np.isfinite(x[:, 8]); x = x[ok]
        if not len(x):
            print('%-36s no attempt' % label); return
        miss = 1000 * np.hypot(x[:, 12], x[:, 13])
        print('%-36s n %2d | at %4.1f s | pad height %5.1f mm (%4.1f to %4.1f) | along %+5.1f (sd %4.1f) across %+5.1f (sd %4.1f) | horizontal miss %5.1f mm (%4.1f to %4.1f) | jaw line %2.0f deg (over 30: %d) | command: miss %5.1f, height %5.1f, lag %4.1f deg%s' % (
            label, len(x), np.median(x[:, 6]), 1000 * np.median(x[:, 8]), 1000 * np.percentile(x[:, 8], 10), 1000 * np.percentile(x[:, 8], 90),
            1000 * x[:, 9].mean(), 1000 * x[:, 9].std(), 1000 * x[:, 10].mean(), 1000 * x[:, 10].std(), np.median(miss), np.percentile(miss, 10), np.percentile(miss, 90),
            np.median(x[:, 11]), (x[:, 11] > 30).sum(), 1000 * np.median(x[:, 14]), 1000 * np.median(x[:, 15]), np.median(x[:, 16]), '' if reach is None else ' | from first movement %.1f s' % np.nanmedian(reach[ok])))
    print('\nmedians (10th to 90th percentile) the first time the jaws come down to block width')
    if ref is not None:
        line('demonstrations, model at readings', ref, ref[:, 17])
    moving = np.array([np.where(np.abs(tr[:, :5] - tr[0, :5]).max(1) > 0.1)[0][:1].tolist() or [np.nan] for tr in T], float)[:, 0]
    line('sim policy, all trials', R, R[:, 6] - moving / 30.0)
    for k, name in enumerate(KINDS):
        m = R[:, 1] == k
        if m.sum():
            line('sim policy: ' + name, R[m])
            print('%-36s attempts per trial: median %d, none in %d of %d' % ('', np.median(R[m, 5]), (R[m, 5] == 0).sum(), m.sum()))
    f = fold(R[:, 2])
    for lo, hi in ((0, 20), (20, 45), (45, 70), (70, 90.01)):
        m = (f >= lo) & (f < hi)
        if m.sum():
            line('sim policy, heading %d to %d deg' % (lo, min(hi, 90)), R[m])
            if ref is not None:
                line('  demonstrations at those headings', ref[(fold(ref[:, 2]) >= lo) & (fold(ref[:, 2]) < hi)])
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(COLS)
            w.writerows([[int(r[0]), KINDS[int(r[1])]] + [round(float(v), 4) for v in r[2:]] for r in R])
        if ref is not None:
            np.save(a.csv.replace('.csv', '_demos.npy'), ref)
    if a.plot:
        plot(R, ref, a.plot, a.title, a.subtitle.replace('\\n', '\n'))


def plot(R, ref, out, title, subtitle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BLOCK = '#191919', '#666666', '#e7e7e7', 0.064
    STYLE = [('#0e3d7e', 'o', True), ('#257de0', 'D', True), ('#84b9f3', '^', True), ('#9c9c9c', 'o', False)]
    panels = ([('Demonstrations: the model at the real joint readings\nwhen the real jaws came down to block width', ref, True)] if ref is not None else []) + [('The policy in the sim: the jaws the first time they come down\nto block width', R, False)]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 5.7), dpi=120, squeeze=False)
    for ax, (head, X, demo) in zip(axes.flat, panels):
        ax.add_patch(plt.Circle((-0.168, 0.262), 0.080, facecolor='#f1f1f1', edgecolor='#c2c2c2', lw=1, zorder=1))
        ax.text(-0.168, 0.262, 'bowl', ha='center', va='center', fontsize=9, color=INK2, zorder=2)
        ax.annotate('arm base', xy=(0.0, 0.062), xytext=(0.0, 0.082), ha='center', va='top', fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle='-|>', color='#c2c2c2', lw=1), annotation_clip=False)
        ok = np.isfinite(X[:, 8]); miss = 1000 * np.hypot(X[ok, 12], X[ok, 13])
        for r in X:
            c, mk, filled = ('#4a4a4a', 'o', True) if demo else STYLE[int(r[1])]
            w = math.radians(r[2]); dx, dy = 0.5 * BLOCK * math.cos(w), 0.5 * BLOCK * math.sin(w)
            ax.plot([r[4] - dy, r[4] + dy], [r[3] - dx, r[3] + dx], color=c, lw=1.6, alpha=0.45, solid_capstyle='round', zorder=3)
            if np.isfinite(r[8]):
                ax.plot([r[4], r[4] + r[13]], [r[3], r[3] + r[12]], color=c, lw=1.0, zorder=4)
                ax.plot([r[4] + r[13]], [r[3] + r[12]], ls='none', marker=mk, ms=5.5, mfc=c if filled else 'white', mec='white' if filled else c, mew=0.8 if filled else 1.3, zorder=5)
        ax.set_title('%s\nmedian distance from the block\'s centre %.0f mm, 9 in 10 within %.0f mm' % (head, np.median(miss), np.percentile(miss, 90)), loc='left', fontsize=9.5, color=INK, pad=6, linespacing=1.4)
        ax.set_xlim(-0.30, 0.32); ax.set_ylim(0.40, 0.06); ax.set_aspect('equal')
        ax.set_xticks(np.arange(-0.2, 0.31, 0.1)); ax.set_yticks(np.arange(0.1, 0.41, 0.1))
        ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color('#c2c2c2'); s.set_linewidth(0.8)
        ax.set_xlabel('y (m), to the right in the overhead picture', fontsize=8.5, color=INK2); ax.set_ylabel('x (m), away from the base', fontsize=8.5, color=INK2)
    used = sorted(set(R[:, 1].astype(int)))
    handles = [plt.Line2D([], [], color=STYLE[k][0], lw=1.0, marker=STYLE[k][1], ms=5.5, mfc=STYLE[k][0] if STYLE[k][2] else 'white', mec='white' if STYLE[k][2] else STYLE[k][0], label='sim trial: ' + KINDS[k]) for k in used]
    if ref is not None:
        handles.insert(0, plt.Line2D([], [], color='#4a4a4a', lw=1.0, marker='o', ms=5.5, mfc='#4a4a4a', mec='white', label='demonstration'))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.005, 0.03), ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    fig.text(0.012, 0.012, 'Faint bar: the block at its start. Line and marker: from the block\'s centre to the midpoint of the two jaw pads at that moment.', ha='left', fontsize=8, color=INK2)
    h = fig.get_figheight(); fig.text(0.012, 1 - 0.12 / h, title, ha='left', va='top', fontsize=13, color=INK)
    if subtitle:
        fig.text(0.012, 1 - 0.40 / h, subtitle, ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.085, 1, 1 - (0.5 + 0.2 * (subtitle.count('\n') + 1 if subtitle else 0)) / h)); fig.savefig(out, facecolor='white'); print('wrote', out)


if __name__ == '__main__':
    main()
