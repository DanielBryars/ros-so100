"""Where on the mat a policy works: block starts drawn as the overhead camera sees the mat, coloured by outcome.

    python tools/analysis/policy_start_map.py --out fig.png --title "..." [--context demo.csv]
        --panel "Sim, at the demonstrated places=demo_exact.csv" --panel "Real arm=real_a.csv@old,real_b.csv" ...
        [--heading-out fig2.png --heading-title "..." --group "Sim=a.csv,b.csv" --group "Real arm=..."]

One panel per --panel "<heading>=<csv>[,<csv>...]". Two kinds of file, told apart by their header:
  tools/sim_policy_eval.py --csv     trial,x0,y0,yaw_deg,x1,y1,z1,max_z,moved,success
  tools/policy_eval_teleop.sh        trial,block_x,block_y,block_yaw_deg,after_on_table,...,success   (real arm)
"@old" after a real-arm file: its block positions were read through the overhead camera pose installed
before 9 Dec 2026 (docs/experiments.md E21); they are moved to where the corrected pose puts them.
Outcomes, sim: in the bowl / lifted above 3 cm but not delivered / moved more than 5 mm / not touched.
Real arm: in the bowl, or left on the mat (the script does not record how far it was moved).
--context: starts drawn small and grey in every panel (e.g. the demonstrated places).
--heading-out: a second figure, the share delivered against how the block lay (0 deg: its long side along
x, pointing away from the base; 90 deg: across), one set of bars per --group.
The map is the overhead picture's way round: the arm's base above the top edge, +y to the right.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'ros2_ws' / 'src' / 'so100_expert'))
BOWL, BOWL_R, BLOCK = (0.262, -0.168), 0.080, 0.064            # scene bowl, rim radius, the block's long side (m)
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
KINDS = [('in the bowl', '#0e3d7e', 'o', True), ('lifted, not delivered', '#257de0', 'D', True),
         ('moved, not lifted', '#84b9f3', '^', True), ('not touched', '#9c9c9c', 'o', False)]
OLD_T, OLD_Q = [0.28603, -0.02679, 0.74159], [0.691886, 0.717439, -0.058257, -0.056404]   # pose installed 30 Nov to 9 Dec 2026


def old_to_new(x, y):
    from scipy.spatial.transform import Rotation as Rot
    from so100_expert.perception import Camera, DUPLO_HEIGHT, DUPLO_STUD
    new = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
    old = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
    old.t, old.R = np.array(OLD_T), Rot.from_quat(OLD_Q).as_matrix()
    z = DUPLO_HEIGHT + DUPLO_STUD
    p = new.pixel_to_plane(*old.project([x, y, z]), z)
    return float(p[0]), float(p[1])


def read(spec):
    """-> list of (x, y, yaw_deg, kind index)"""
    path, old = (spec[:-4], True) if spec.endswith('@old') else (spec, False)
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        if 'x0' in r:
            k = 0 if int(r['success']) else (1 if float(r['max_z']) > 0.03 else (2 if float(r['moved']) > 0.005 else 3))
            out.append((float(r['x0']), float(r['y0']), float(r['yaw_deg']), k))
        else:
            x, y = float(r['block_x']), float(r['block_y'])
            if old:
                x, y = old_to_new(x, y)
            out.append((x, y, float(r['block_yaw_deg']), 0 if int(r['success']) else 2))
    return out


SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']
BINS = [(0, 20, 'within 20 deg of x:\nup and down in the overhead picture'), (20, 45, '20 to 45 deg'), (45, 70, '45 to 70 deg'), (70, 90.01, '70 to 90 deg:\nleft to right in the picture')]


def headline(fig, title, subtitle):
    """title and a smaller subtitle at the top left; -> the fraction of the figure's height left for the plots"""
    h = fig.get_figheight(); lines = subtitle.count('\n') + 1 if subtitle else 0
    fig.text(0.012, 1 - 0.12 / h, title, ha='left', va='top', fontsize=13, color=INK)
    if subtitle:
        fig.text(0.012, 1 - 0.40 / h, subtitle, ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.35)
    return 1 - (0.50 + 0.20 * lines) / h


def heading_chart(groups, out, title, subtitle):
    subtitle = subtitle.replace('\\n', '\n')
    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=120)
    width = 0.8 / len(groups)
    for g, spec in enumerate(groups):
        name, files = spec.split('=', 1)
        pts = [p for f in files.split(',') for p in read(f)]
        fold = np.abs(((np.array([p[2] for p in pts]) + 90) % 180) - 90); ok = np.array([p[3] == 0 for p in pts])
        for b, (lo, hi, _) in enumerate(BINS):
            m = (fold >= lo) & (fold < hi); x = b + (g - (len(groups) - 1) / 2) * width
            if not m.sum():
                continue
            share = 100 * ok[m].mean()
            ax.bar(x, share, width=width * 0.92, color=SERIES[g], edgecolor='white', linewidth=1.5, label=name if b == 0 else None, zorder=3)
            ax.text(x, share + 2, '%d of %d' % (ok[m].sum(), m.sum()), ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_xticks(range(len(BINS))); ax.set_xticklabels([b[2] for b in BINS], fontsize=9, color=INK2)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('blocks delivered into the bowl (%)', fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=9, length=0); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sname, sp in ax.spines.items():
        sp.set_visible(sname == 'bottom'); sp.set_color('#c2c2c2')
    ax.legend(loc='upper right', frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel('how the block lay at the start: its long side against the x axis', fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, headline(fig, title, subtitle))); fig.savefig(out, facecolor='white'); print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default=''); ap.add_argument('--subtitle', default=''); ap.add_argument('--context', default='')
    ap.add_argument('--cols', type=int, default=2)
    ap.add_argument('--heading-out', default=''); ap.add_argument('--heading-title', default=''); ap.add_argument('--heading-subtitle', default='')
    ap.add_argument('--group', action='append', default=[])
    a = ap.parse_args()
    ctx = read(a.context) if a.context else []
    n = len(a.panel); cols = min(a.cols, n); rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.3 * cols, 3.75 * rows + 1.5), dpi=120, squeeze=False)
    used = set()
    for ax, spec in zip(axes.flat, a.panel):
        head, files = spec.split('=', 1)
        pts = [p for f in files.split(',') for p in read(f)]
        real = any('x0' not in open(f[:-4] if f.endswith('@old') else f).readline() for f in files.split(','))
        ax.add_patch(plt.Circle((BOWL[1], BOWL[0]), BOWL_R, facecolor='#f1f1f1', edgecolor='#c2c2c2', lw=1, zorder=1))
        ax.text(BOWL[1], BOWL[0], 'bowl', ha='center', va='center', fontsize=9, color=INK2, zorder=2)
        ax.annotate('arm base', xy=(0.0, 0.062), xytext=(0.0, 0.082), ha='center', va='top', fontsize=8.5, color=INK2,
                    arrowprops=dict(arrowstyle='-|>', color='#c2c2c2', lw=1), annotation_clip=False)
        if ctx:
            ax.plot([p[1] for p in ctx], [p[0] for p in ctx], ls='none', marker='.', ms=4, color='#c2c2c2', zorder=2)
        for x, y, yaw, k in pts:
            name, col, mk, filled = KINDS[k]; used.add(k)
            w = math.radians(yaw); dx, dy = 0.5 * BLOCK * math.cos(w), 0.5 * BLOCK * math.sin(w)
            ax.plot([y - dy, y + dy], [x - dx, x + dx], color=col, lw=2.2, solid_capstyle='round', zorder=3)
            ax.plot([y], [x], ls='none', marker=mk, ms=6.5, mfc=col if filled else 'white', mec='white' if filled else col, mew=1.0 if filled else 1.4, zorder=4)
        good = sum(p[3] == 0 for p in pts)
        ax.set_title('%s: %d of %d in the bowl' % (head, good, len(pts)), loc='left', fontsize=11, color=INK, pad=6)
        ax.set_xlim(-0.30, 0.32); ax.set_ylim(0.40, 0.06); ax.set_aspect('equal')
        ax.set_xticks(np.arange(-0.2, 0.31, 0.1)); ax.set_yticks(np.arange(0.1, 0.41, 0.1))
        ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color('#c2c2c2'); s.set_linewidth(0.8)
        ax.set_xlabel('y (m), to the right in the overhead picture', fontsize=8.5, color=INK2)
        ax.set_ylabel('x (m), away from the base', fontsize=8.5, color=INK2)
        if real and 2 in {p[3] for p in pts}:
            ax.text(0.31, 0.39, 'real arm: light = left on the mat', ha='right', va='bottom', fontsize=8, color=INK2)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=2.2, marker=m, ms=6.5, mfc=c if f else 'white', mec='white' if f else c, label=nm) for i, (nm, c, m, f) in enumerate(KINDS) if i in used]
    if ctx:
        handles.append(plt.Line2D([], [], ls='none', marker='.', ms=5, color='#c2c2c2', label='where the block lay in the demonstrations'))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.005, 0.022), ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK,
               handlelength=1.6, columnspacing=1.6)
    fig.text(0.012, 0.008, 'Each bar is one block start, drawn at the block\'s length and heading.', ha='left', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.065, 1, headline(fig, a.title, a.subtitle.replace('\\n', '\n'))), h_pad=2.2)
    fig.savefig(a.out, facecolor='white'); print('wrote', a.out)
    if a.heading_out:
        heading_chart(a.group, a.heading_out, a.heading_title, a.heading_subtitle)


if __name__ == '__main__':
    main()
