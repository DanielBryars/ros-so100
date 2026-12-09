"""Side to side: the sweep touches across the mat, the two sides against each other, and the sides against
straight ahead.

    python tools/analysis/sweep_side.py outputs/touch_20261209/s1/points.csv outputs/touch_20261209/s1/touch_side.png [--cond arc]

From the table written by sweep_points.py --csv: shoulder-lift sweeps at 10 deg pitch (of one condition,
default the unmarked touches), means over the repeats of a spot, model's lowest gripper vertex at the touch.
The spots may lie on rows of constant x or on arcs about the base (found from the aimed positions).

  left     touch height against the sideways position of the touch, one line per row or arc
  middle   +y spot minus its mirror image at -y, against how far apart the two are: odd in y, which is what
           a tilt between the arm's frame and the mat about the forward axis does (slope = the tilt)
  right    mean of the two mirror images minus the straight-ahead touch at the same distance from the pan
           axis (interpolated along y = 0), against the pan angle: even in y. The arm is in the same pose
           wherever the distance from the PAN AXIS is the same (the axis stands 39 mm in front of the base
           frame's origin, so distance from the origin is not the same thing), so this is zero unless the
           mat is not square to the pan axis fore and aft, or something else outside the lift, elbow and
           wrist depends on direction.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import mujoco                     # noqa: E402
import numpy as np                # noqa: E402

INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
RAMP = ['#9cc4f3', '#74aced', '#4f95e6', '#2b7bd9', '#1858a8', '#0b2f66']             # one hue, light (near) to dark (far)
plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'font.family': 'DejaVu Sans'})

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_m = mujoco.MjModel.from_xml_path(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml')); _d = mujoco.MjData(_m); mujoco.mj_forward(_m, _d)
PAN = _d.xanchor[mujoco.mj_name2id(_m, mujoco.mjtObj.mjOBJ_JOINT, 'shoulder_pan')][:2].copy()        # where the pan axis stands, base frame

ap = argparse.ArgumentParser()
ap.add_argument('points'); ap.add_argument('out'); ap.add_argument('--cond', default='')
args = ap.parse_args()
R = [r for r in csv.DictReader(open(args.points)) if r['cond'] == args.cond and r['joint'] == 'sl' and float(r['pitch']) == 10.0
     and abs(float(r['loadcorner_tip_mm']) - float(r['touch_tip_mm'])) <= 3.0]                     # as sweep_fit.py
aim_r = lambda r: round(float(np.hypot(float(r['x']) - PAN[0], float(r['y']) - PAN[1])), 2)        # noqa: E731  aimed distance from the pan axis
arcs = len({aim_r(r) for r in R}) < len({round(float(r['x']), 2) for r in R})
row_of = aim_r if arcs else (lambda r: round(float(r['x']), 3))
S = {}
for k in sorted({(round(float(r['x']), 3), round(float(r['y']), 3)) for r in R}):
    rr = [r for r in R if (round(float(r['x']), 3), round(float(r['y']), 3)) == k]
    f = lambda c: float(np.mean([float(r[c]) for r in rr]))                                        # noqa: E731
    S[k] = dict(row=row_of(rr[0]), y=f('touch_y'), x=f('touch_x'), touch=f('touch_lowest_mm'), n=len(rr),
                spread=float(np.ptp([float(r['touch_lowest_mm']) for r in rr])) if len(rr) > 1 else np.nan)
    S[k]['reach'] = float(np.hypot(S[k]['x'] - PAN[0], S[k]['y'] - PAN[1])); S[k]['az'] = float(np.degrees(np.arctan2(S[k]['y'] - PAN[1], S[k]['x'] - PAN[0])))   # from the pan axis
rows = sorted({s['row'] for s in S.values()})
col = {r: RAMP[int(round(i * (len(RAMP) - 1) / max(1, len(rows) - 1)))] for i, r in enumerate(rows)}
ahead = sorted((s for k, s in S.items() if k[1] == 0), key=lambda s: s['reach'])
ar, at = np.array([s['reach'] for s in ahead]), np.array([s['touch'] for s in ahead])
pairs = []                                      # (row, |y| between the two, azimuth, +y minus -y, mean of the two minus straight ahead)
for (x, y), a in S.items():
    b = S.get((x, round(-y, 3)))
    if y > 0 and b:
        r = (a['reach'] + b['reach']) / 2
        even = (a['touch'] + b['touch']) / 2 - np.interp(r, ar, at) if len(ahead) > 1 and ar.min() - 0.004 <= r <= ar.max() + 0.004 else np.nan
        pairs.append((a['row'], (a['y'] - b['y']) / 2, (a['az'] - b['az']) / 2, a['touch'] - b['touch'], even, r))
P = np.array([p[1:] for p in pairs]); prow = [p[0] for p in pairs]
slope = float((2 * P[:, 0]) @ P[:, 2] / ((2 * P[:, 0]) @ (2 * P[:, 0])))            # mm per m of y, line through zero
res = P[:, 2] - slope * 2 * P[:, 0]; ev = P[:, 3][np.isfinite(P[:, 3])]
n_sw = sum(s['n'] for s in S.values()); rep = float(np.nanmedian([s['spread'] for s in S.values()]))
print('pan axis at x %.4f, y %.4f m' % tuple(PAN))
print('%d sweeps at %d spots (%s), pan angle to %.0f deg either side; repeats of a spot differ by %.2f mm in the median' % (n_sw, len(S), 'arcs' if arcs else 'rows of x', P[:, 1].max(), rep))
print('+y minus -y, %d pairs: %.2f to %.2f mm; slope %+.2f mm per m of y (%.2f deg about the forward axis); scatter about that line %.2f mm' % (
    len(pairs), P[:, 2].min(), P[:, 2].max(), slope, np.degrees(np.arctan(slope / 1000)), res.std()))
print('mean of the two sides minus straight ahead at the same distance from the pan axis, %d pairs: %+.2f to %+.2f mm, mean %+.2f' % (len(ev), ev.min(), ev.max(), ev.mean()))
for p in sorted(pairs, key=lambda p: p[2]):
    print('   %s %.2f  |y| %.3f  pan angle %4.1f  from the pan axis %.3f   +y minus -y %+5.2f   sides minus straight ahead %+5.2f' % ('arc' if arcs else 'row x', p[0], p[1], p[2], p[5], p[3], p[4]))
if len(ev) >= 3:                               # the even part as a fore-and-aft slope of the mat in the arm's frame: z = p x, so at equal distance from the pan axis p r (cos az - 1)
    g = np.array([p[5] * (np.cos(np.radians(p[2])) - 1) for p in pairs])[np.isfinite(P[:, 3])]
    pf = float(g @ ev / (g @ g)); print('as a fore-and-aft slope: %+.1f mm per m of x (%.2f deg), residual sd %.2f mm (sd of the even part itself %.2f)' % (pf, np.degrees(np.arctan(pf / 1000)), (ev - pf * g).std(), ev.std()))


def style(ax, title):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=11.5, loc='left', pad=10, color=INK, linespacing=1.4)


def dots(ax, xs, ys, c):
    ax.plot(xs, ys, linestyle='none', marker='o', markersize=8.5, markerfacecolor=c, markeredgecolor=SURF, markeredgewidth=1.5)


fig = plt.figure(figsize=(15.5, 6.8), dpi=160, facecolor=SURF)
fig.text(0.04, 0.95, 'Side to side: the two sides differ by a %.2f deg tilt; with that taken out, the sides are within %.1f mm of straight ahead (mean %+.1f)' % (
    np.degrees(np.arctan(abs(slope) / 1000)), np.abs(ev).max(), round(float(ev.mean()), 1) + 0.0), fontsize=14, fontweight='bold')
fig.text(0.04, 0.925, 'Height of the model\'s lowest gripper vertex when the real tip touches the mat (mm), gripper 10 deg from vertical. %d sweeps at %d spots, each spot twice; repeats agree to %.1f mm.\n'
         '-y is the bowl\'s side of the mat, +y the side away from it. Colour: %s, light near the base to dark far out.' % (n_sw, len(S), rep, 'distance of the arc from the pan axis' if arcs else 'forward distance x of the row'),
         fontsize=10.5, color=INK2, va='top', linespacing=1.5)
ax = fig.add_axes([0.05, 0.11, 0.33, 0.64]); style(ax, 'Across the mat, one line per %s' % ('arc (distance from the pan axis)' if arcs else 'row (forward distance x)'))
for r in rows:
    pts = sorted((s for s in S.values() if s['row'] == r), key=lambda s: s['y'])
    ax.plot([s['y'] for s in pts], [s['touch'] for s in pts], color=col[r], linewidth=2, solid_capstyle='round')
    dots(ax, [s['y'] for s in pts], [s['touch'] for s in pts], col[r])
    ax.text(pts[-1]['y'] + 0.014, pts[-1]['touch'], '%.2f m' % r, color=INK, fontsize=10, va='center', bbox=dict(facecolor=SURF, edgecolor='none', pad=1.2), zorder=5)
span = max(abs(s['y']) for s in S.values()) + 0.02
ax.set_xlim(-span, span + 0.06); ax.axvline(0, color=GRID, linewidth=1.2)
ax.set_xlabel('sideways position of the touch, y (m)'); ax.set_ylabel('model height at the touch (mm)')

ax = fig.add_axes([0.445, 0.11, 0.235, 0.64]); style(ax, 'Mirror-image spots: +y minus -y')
xx = np.array([0, P[:, 0].max() * 1.08]); ax.plot(xx, slope * 2 * xx, color=INK2, linewidth=1.6, linestyle=(0, (5, 3)))
for r in rows:
    k = [i for i, pr in enumerate(prow) if pr == r]
    dots(ax, P[k, 0], P[k, 2], col[r])
ax.axhline(0, color=GRID, linewidth=1.2); ax.set_xlim(0, xx[1]); ax.set_ylim(min(-0.3, P[:, 2].min() - 0.3), max(3.2, P[:, 2].max() + 0.5))
ax.text(0.04, 0.96, 'dashed: a tilt of %.2f deg about the forward\naxis (%.1f mm per m of y); scatter %.1f mm' % (np.degrees(np.arctan(abs(slope) / 1000)), abs(slope), res.std()),
        transform=ax.transAxes, fontsize=9.5, color=INK2, va='top', linespacing=1.4)
ax.set_xlabel('how far each spot is from the centre line, |y| (m)'); ax.set_ylabel('difference between the two sides (mm)')

ax = fig.add_axes([0.745, 0.11, 0.235, 0.64]); style(ax, 'Both sides together against straight\nahead at the same distance from the pan axis')
for r in rows:
    k = [i for i, pr in enumerate(prow) if pr == r]
    dots(ax, P[k, 1], P[k, 3], col[r])
ax.axhline(0, color=INK2, linewidth=1.2); ax.set_xlim(0, P[:, 1].max() * 1.08); ax.set_ylim(min(-1.6, np.nanmin(P[:, 3]) - 0.3), max(1.6, np.nanmax(P[:, 3]) + 0.5))
ax.text(0.04, 0.96, 'zero: no dependence on direction', transform=ax.transAxes, fontsize=9.5, color=INK2, va='top')
ax.set_xlabel('pan angle to the side of straight ahead (deg)'); ax.set_ylabel('mean of the two sides less straight ahead (mm)')
fig.savefig(args.out, facecolor=SURF); print('wrote', args.out)
