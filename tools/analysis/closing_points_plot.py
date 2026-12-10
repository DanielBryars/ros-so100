"""Figure and summary for tools/analysis/closing_points.py: where the jaws close relative to the block,
policies against the demonstrations, in the sim and on the real arm.

    python tools/analysis/closing_points_plot.py DIR out.png --real <run>[,<run>] --sim-prefix e31_
        [--policies T7,T8,T10s1,T10s3] [--notes "45 real demonstrations;+ 36 sim twins;..."] [--title "..."]

Reads DIR/closings_demos.csv, DIR/closings_real_<run>.csv and DIR/closings_sim_<prefix><policy>.csv.
One panel per policy and world (top row sim, bottom row real arm), in the gripper's own frame:
x, the block's middle to the side of the jaws; y, the room between the fixed jaw and the block's near
face. Grey: the demonstrations. Filled circle: the jaws closed on the block; cross: on nothing.
Prints, per policy and world, the closings, how many took the block, and how far they lie from the
middle of the demonstrations; and the outcome by that distance.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('out'); ap.add_argument('--real', default=''); ap.add_argument('--sim-prefix', default='')
ap.add_argument('--policies', default='T7,T8,T10s1,T10s3')
ap.add_argument('--notes', default='45 real demonstrations;+ 36 sim twins;+ 130 turned sim copies;the same, another seed')
ap.add_argument('--title', default='')
a = ap.parse_args()
POL = a.policies.split(','); NOTE = dict(zip(POL, a.notes.split(';')))
HELD, AIR, INK, INK2, RULE = '#257de0', '#c2410c', '#191919', '#666666', '#c2c2c2'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': RULE, 'axes.linewidth': 0.8,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.labelcolor': INK2})


def read(name):
    f = os.path.join(a.dir, name)
    return [r for r in csv.DictReader(open(f)) if r.get('clear_mm')] if os.path.exists(f) else []


D = read('closings_demos.csv')
dx = np.array([float(r['side_mm']) for r in D]); dy = np.array([float(r['clear_mm']) for r in D]); mid = (np.median(dx), np.median(dy))
dist = lambda r: float(np.hypot(float(r['side_mm']) - mid[0], float(r['clear_mm']) - mid[1]))
on = lambda r: r['hold'] != 'air'
real = [r for run in a.real.split(',') if run for r in read('closings_real_%s.csv' % run)]
sim = {p: read('closings_sim_%s%s.csv' % (a.sim_prefix, p)) for p in POL}
print('demonstrations: %d, middle at side %.1f, room %.1f mm; a demonstration lies a median %.1f mm from it (furthest %.1f)' % (len(D), mid[0], mid[1], np.median([dist(r) for r in D]), max(dist(r) for r in D)))

fig, ax = plt.subplots(2, len(POL), figsize=(3.45 * len(POL), 7.7), sharex=True, sharey=True)
fig.subplots_adjust(left=0.065, right=0.99, top=0.835, bottom=0.115, wspace=0.06, hspace=0.17)
for c, pol in enumerate(POL):
    for r_, (rows, world) in enumerate(((sim[pol], 'sim'), ([r for r in real if r['policy'] == pol], 'real arm'))):
        x = ax[r_, c]
        x.axhspan(-100, 0, color='#f3f1ec', lw=0, zorder=0)
        x.axhline(0, color=RULE, lw=0.8, zorder=1); x.axvline(0, color=RULE, lw=0.8, zorder=1)
        x.scatter(dx, dy, s=13, color='#9d9d9d', alpha=0.8, lw=0, zorder=2, label='demonstration (%d)' % len(D))
        clip = lambda r: (max(-68, min(68, float(r['side_mm']))), max(-58, min(78, float(r['clear_mm']))))     # marks beyond the frame sit on its edge
        H = [clip(r) for r in rows if on(r)]; A = [clip(r) for r in rows if not on(r)]
        if A: x.scatter(*zip(*A), s=44, marker='x', color=AIR, lw=1.8, zorder=3, label='jaws shut on nothing')
        if H: x.scatter(*zip(*H), s=46, color=HELD, edgecolor='white', lw=1.0, zorder=4, label='jaws closed on the block')
        d = np.array([dist(r) for r in rows]); o = np.array([on(r) for r in rows], bool)
        x.set_title('%s  ·  %s' % (pol, world), fontsize=10.5, color=INK, loc='left', fontweight='bold')
        x.text(0.03, 0.97, (NOTE.get(pol, '') + '\n' if r_ == 0 else '') + ('%d closings, %d on the block\nmedian %.0f mm from the\ndemonstrations\' middle' % (len(rows), o.sum(), np.median(d)) if len(rows) else 'no closings'),
               transform=x.transAxes, va='top', fontsize=8.5, color=INK2, linespacing=1.35)
        x.set_xlim(-70, 70); x.set_ylim(-60, 80); x.set_aspect('equal'); x.tick_params(length=0)
        for n, sp in x.spines.items(): sp.set_visible(n in ('bottom', 'left'))
        if r_ == 1: x.set_xlabel('block\'s middle to the side of the jaws (mm)')
        if c == 0: x.set_ylabel('room between fixed jaw and block (mm)')
        if len(rows):
            print('%-6s %-8s closings %2d, on the block %2d (first closings %2d of %2d) | from the demonstrations\' middle: median %4.1f mm, on the block %4.1f, on nothing %4.1f | within 20 mm: %2d | tip height median %4.1f mm, above 27 mm: %d' % (
                pol, world, len(rows), o.sum(), sum(on(r) for r in rows if r['closing'] == '1'), sum(r['closing'] == '1' for r in rows), np.median(d), np.median(d[o]) if o.any() else float('nan'), np.median(d[~o]) if (~o).any() else float('nan'),
                (d <= 20).sum(), np.median([float(r['tip_z_mm']) for r in rows]), sum(float(r['tip_z_mm']) > 27 for r in rows)))
h, l = [], []
for x in ax.ravel():
    for hh, ll in zip(*x.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
order = sorted(range(len(l)), key=lambda i: ('demonstration' not in l[i], 'block' not in l[i]))
h = [h[i] for i in order] + [plt.Rectangle((0, 0), 1, 1, fc='#f3f1ec', ec=RULE, lw=0.6)]; l = [l[i] for i in order] + ['below 0: the fixed jaw comes down on the block']
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9.5)
for world, rows in (('sim', [r for p in POL for r in sim[p]]), ('real arm', real)):
    d = np.array([dist(r) for r in rows]); o = np.array([on(r) for r in rows], bool)
    if len(rows):
        print('%s, all: %d closings, %d on the block, median %.1f mm from the middle; by distance: %s' % (world, len(rows), o.sum(), np.median(d),
              ', '.join('%s mm %d of %d' % (lab, (o & (d >= lo) & (d < hi)).sum(), ((d >= lo) & (d < hi)).sum()) for lab, lo, hi in (('under 15', 0, 15), ('15 to 30', 15, 30), ('30 to 45', 30, 45), ('over 45', 45, 1e9)))))
R = [dist(r) for r in real]; S = [dist(r) for p in POL for r in sim[p]]
fig.suptitle(a.title or 'On the arm the policies close the jaws a median %.0f mm from where the demonstrations do; in the sim, %.0f mm' % (np.median(R) if R else float('nan'), np.median(S) if S else float('nan')),
             fontsize=13, color=INK, x=0.012, ha='left', fontweight='bold', y=0.985)
fig.text(0.012, 0.938, 'Each mark is one closing of the gripper at the block, placed by where the block lay before the arm came, as seen from the gripper.\n'
         'From the joint angles, with the same arm model for demonstrations, sim and real arm. The demonstrations (grey, the same %d in every panel) all took the block.' % len(D), fontsize=8.8, color=INK2, va='top', linespacing=1.4)
fig.savefig(a.out, dpi=130); print('wrote', a.out)
