"""Figures of the single-joint sweep touches (from the table written by sweep_points.py --csv).

    python tools/analysis/sweep_plot.py outputs/touch_20261209/s1/points.csv outputs/touch_20261209/s1

writes touch_map.png (the touch height over the mat in 3D and against reach) and touch_parts.png (the part
that goes with the load and the part that does not, against reach and against gripper pitch).
All heights are of the model's lowest gripper vertex, means over the repeats of a spot.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'
PITCH_RAMP = {0.0: '#a9cdf5', 10.0: '#5c9eea', 25.0: '#1f66c1', 40.0: '#0d3a78'}     # one hue, light to dark
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'font.family': 'DejaVu Sans'})

R = [r for r in csv.DictReader(open(sys.argv[1])) if r['cond'] == '' and abs(float(r['loadcorner_tip_mm']) - float(r['touch_tip_mm'])) <= 3.0]   # as sweep_fit.py
out = sys.argv[2]
key = lambda r: (r['joint'], float(r['pitch']), float(r['x']), float(r['y']))      # noqa: E731
S = {}
for k in sorted({key(r) for r in R}):
    rr = [r for r in R if key(r) == k]
    f = lambda c: float(np.nanmean([float(r[c]) for r in rr]))                      # noqa: E731
    off = f('touch_lowest_mm') - f('touch_tip_mm')
    S[k] = dict(touch=f('touch_lowest_mm'), tx=f('touch_x'), ty=f('touch_y'), n=len(rr),
                mid=f('noload_mid_mm') + off, down=f('noload_down_mm') + off, up=f('noload_up_mm') + off)
    S[k]['reach'] = float(np.hypot(S[k]['tx'], S[k]['ty']))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def dots(ax, xs, ys, col, hollow=False, **kw):
    ax.plot(xs, ys, linestyle='none', marker='o', markersize=8.5, markerfacecolor=SURF if hollow else col, markeredgecolor=col if hollow else SURF, markeredgewidth=1.8 if hollow else 1.5, **kw)


sides = [('straight ahead (y = 0)', BLUE, lambda yy: yy == 0), ('away from the bowl (+y)', ORANGE, lambda yy: yy > 0), ('bowl side (-y)', GREEN, lambda yy: yy < 0)]
grid = {k: v for k, v in S.items() if k[0] == 'sl' and k[1] == 10.0}
elb = {k: v for k, v in S.items() if k[0] == 'el'}
n_touch = sum(v['n'] for v in grid.values()) + sum(v['n'] for v in elb.values())

# ---- figure 1: the touch height over the mat, and against reach
fig = plt.figure(figsize=(14.5, 6.6), dpi=160, facecolor=SURF)
lo, hi = min(v['touch'] for v in grid.values()), max(v['touch'] for v in grid.values())
fig.text(0.04, 0.945, 'When the real jaw tip touches the mat the model still stands %.0f to %.0f mm above it, more the further out' % (lo, hi), fontsize=14.5, fontweight='bold')
fig.text(0.04, 0.925, 'Height of the model\'s lowest gripper vertex at the moment the real tip touches the mat (mm), gripper 10 deg from vertical. '
         '%d sweeps at %d spots,\n9 Dec, bowl removed. The two sides differ by about 1 mm.' % (n_touch, len(grid) + len(elb)), fontsize=10.5, color=INK2, va='top', linespacing=1.5)
ax = fig.add_axes([0.0, 0.05, 0.55, 0.82], projection='3d', facecolor=SURF)
ax.set_xlim(0, 0.40); ax.set_ylim(-0.25, 0.25); ax.set_zlim(0, 24)
ax.set_box_aspect((4, 5, 1.92))          # 0.40 m : 0.50 m : 24 mm drawn as 4 : 5 : 1.92, so height is 8 times exaggerated
for lab, col, pick in sides:
    pts = [v for k, v in grid.items() if pick(k[3])]
    for v in pts:
        ax.plot([v['tx']] * 2, [v['ty']] * 2, [0, v['touch']], color=col, linewidth=1.6, solid_capstyle='round')
        ax.plot([v['tx']], [v['ty']], [0], marker='o', markersize=2.6, color=col, alpha=0.45)
    ax.plot([v['tx'] for v in pts], [v['ty'] for v in pts], [v['touch'] for v in pts], linestyle='none', marker='o', markersize=8, markerfacecolor=col, markeredgecolor=SURF, markeredgewidth=1.4, label=lab)
ax.plot([0], [0], [0], marker='s', markersize=8, color=INK)
ax.text(0.0, 0.0, 1.8, 'arm base', color=INK2, fontsize=9.5, ha='center')
ends = sorted((v for k, v in grid.items() if k[3] == 0), key=lambda v: v['tx'])
for v in (ends[0], ends[-1]):
    ax.text(v['tx'], v['ty'] + 0.012, v['touch'] + 1.2, '%.0f mm' % v['touch'], color=INK, fontsize=10.5, ha='center', fontweight='bold')
ax.set_xlabel('forward from the base, x (m)', labelpad=8); ax.set_ylabel('sideways, y (m)', labelpad=10); ax.set_zlabel('model height at the touch (mm)', labelpad=2)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2]); ax.set_zticks([0, 10, 20])
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    a.pane.set_facecolor(SURF); a.pane.set_edgecolor(GRID); a._axinfo['grid'].update(color=GRID, linewidth=0.8)
ax.view_init(elev=24, azim=-58)
ax.legend(loc='upper left', bbox_to_anchor=(0.05, 0.97), frameon=False, fontsize=10, handletextpad=0.3)
fig.text(0.04, 0.035, 'Each stem stands where the tip touched. Height is drawn 8 times exaggerated.', fontsize=9.5, color=INK2)

ax2 = fig.add_axes([0.61, 0.14, 0.35, 0.63], facecolor=SURF)
for lab, col, pick in sides:
    pts = [v for k, v in grid.items() if pick(k[3])]
    dots(ax2, [v['reach'] for v in pts], [v['touch'] for v in pts], col)
    pe = [v for k, v in elb.items() if pick(k[3])]
    dots(ax2, [v['reach'] for v in pe], [v['touch'] for v in pe], col, hollow=True)
dots(ax2, [], [], INK2, label='shoulder joint sweeping'); dots(ax2, [], [], INK2, hollow=True, label='elbow joint sweeping')
ax2.legend(loc='upper left', frameon=False, fontsize=9.5, handletextpad=0.2)
ax2.set_xlim(0.14, 0.39); ax2.set_ylim(-2, 24); ax2.axhline(0, color='#b0b0b0', linewidth=1)
ax2.set_xlabel('reach: distance of the touch from the base axis (m)'); ax2.set_ylabel('model height at the touch (mm)')
ax2.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35]); ax2.set_yticks([0, 5, 10, 15, 20]); style(ax2)
ax2.set_title('The same touches against reach', fontsize=11.5, loc='left', color=INK, pad=10)
fig.savefig(os.path.join(out, 'touch_map.png'), facecolor=SURF)

# ---- figure 2: the two parts
fig = plt.figure(figsize=(14.5, 6.0), dpi=160, facecolor=SURF)
gv = [v['touch'] - v['mid'] for k, v in grid.items() if k[3] == 0]
fig.text(0.04, 0.935, 'The arm gives %.0f to %.0f mm under its own weight; the rest stays when the mat carries it, and shifts with gripper pitch' % (min(gv), max(gv)), fontsize=13, fontweight='bold')
fig.text(0.04, 0.905, 'Shoulder sweeps straight ahead (y = 0). "No load" is the model height at which the shoulder motor carries nothing while the tip rests on the mat;\n'
         'the shaded band is its uncertainty from the joint\'s friction (way down against way up). Heights of the model\'s lowest gripper vertex.', fontsize=10.5, color=INK2, va='top', linespacing=1.5)
a1 = fig.add_axes([0.06, 0.13, 0.40, 0.62], facecolor=SURF)
line = sorted((v for k, v in grid.items() if k[3] == 0), key=lambda v: v['reach'])
rr = [v['reach'] for v in line]
a1.fill_between(rr, [v['up'] for v in line], [v['down'] for v in line], color=ORANGE, alpha=0.14, linewidth=0)
a1.plot(rr, [v['touch'] for v in line], color=INK2, linewidth=2, solid_capstyle='round'); dots(a1, rr, [v['touch'] for v in line], INK2)
a1.plot(rr, [v['touch'] - v['mid'] for v in line], color=BLUE, linewidth=2, solid_capstyle='round'); dots(a1, rr, [v['touch'] - v['mid'] for v in line], BLUE)
a1.plot(rr, [v['mid'] for v in line], color=ORANGE, linewidth=2, solid_capstyle='round'); dots(a1, rr, [v['mid'] for v in line], ORANGE)
e = line[-1]
a1.text(e['reach'] + 0.006, e['touch'], 'at the touch', color=INK, fontsize=10, va='center')
a1.text(e['reach'] + 0.006, e['touch'] - e['mid'], 'goes with the load\n(the arm giving)', color=INK, fontsize=10, va='center')
a1.text(e['reach'] + 0.006, e['mid'], 'no load\n(does not go)', color=INK, fontsize=10, va='center')
a1.set_xlim(0.14, 0.43); a1.set_ylim(-8, 24); a1.axhline(0, color='#b0b0b0', linewidth=1)
a1.set_xlabel('reach (m)'); a1.set_ylabel('model height (mm)'); a1.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35]); a1.set_yticks([-5, 0, 5, 10, 15, 20]); style(a1)
a1.set_title('Gripper 10 deg from vertical:\nthe touch height and its two parts', fontsize=10.5, loc='left', color=INK, pad=10)

for j, (name, val, ttl) in enumerate((('give', lambda v: v['touch'] - v['mid'], 'Goes with the load:\nmuch the same at every pitch'),
                                      ('no load', lambda v: v['mid'], 'No load:\nlower at steeper pitch'))):
    a = fig.add_axes([0.545 + 0.235 * j, 0.13, 0.195, 0.62], facecolor=SURF)
    for p, col in PITCH_RAMP.items():
        pts = sorted((v for k, v in S.items() if k[0] == 'sl' and k[1] == p and k[3] == 0), key=lambda v: v['reach'])
        if not pts:
            continue
        a.plot([v['reach'] for v in pts], [val(v) for v in pts], color=col, linewidth=2, solid_capstyle='round')
        dots(a, [v['reach'] for v in pts], [val(v) for v in pts], col, label='%.0f deg' % p)
    a.set_xlim(0.15, 0.36); a.set_ylim(-10, 18); a.axhline(0, color='#b0b0b0', linewidth=1)
    a.set_xlabel('reach (m)'); a.set_xticks([0.20, 0.25, 0.30, 0.35]); a.set_yticks([-10, -5, 0, 5, 10, 15]); style(a)
    if j == 0:
        a.set_ylabel('model height (mm)')
        a.legend(loc='upper left', frameon=False, fontsize=9.5, handletextpad=0.2, title='gripper pitch', title_fontsize=9.5)
    a.set_title(ttl, fontsize=10.5, loc='left', color=INK, pad=10)
fig.savefig(os.path.join(out, 'touch_parts.png'), facecolor=SURF)
print('wrote touch_map.png and touch_parts.png in', out)
