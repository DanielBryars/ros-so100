"""Backbone x coordinate token on T10's data (E34): collate the sim scores of the four conditions.

    .venv-train/Scripts/python.exe tools/analysis/model_grid.py [--plot outputs/sim_t12/e34_model_grid.png]

Reads, per run <tag>, what outputs/sim_t12/eval.sh leaves in outputs/sim_t12 (plain ACT's four runs: outputs/sim_t11, E27, and
their reset-area trials run again with the paths kept in outputs/sim_t12):
  <tag>_<set>.csv, .npz, .log      tools/sim_policy_eval.py --csv --traj; sets demo, j10, area, stripbox, and for a checkpoint
                                   with the coordinate token area_dx40, area_dy40 (the place it is told 40 mm off in x or y)
  closings/closings_sim_<tag>.csv  tools/analysis/closing_points.py sim <tag>_area.npz <tag> --out outputs/sim_t12/closings
  <tag>_real_heldout.log           tools/analysis/heldout_error.py on the four real episodes no run was trained on
  <tag>_first_chunk.npz            tools/analysis/first_chunk_aim.py: the first plan from each real first frame
and outputs/closing_points/closings_demos.csv (closing_points.py demos). Prints the tables and writes
outputs/sim_t12/summary.csv.

Measures of where a trial goes wrong, all in the reset area (49 places, seed 0):
  first closing   closing_points.py's first closing of the jaws at the block in each trial: turn_deg (the jaws' opening
                  against the block's short side; 0: square across the 32 mm; a turn taken at random has a median of 45),
                  side_mm (how far the block's middle lies to the side of the jaws), hold (block | air)
  told 40 mm off  where the jaw pads' midpoint is at tick 99, the end of the first plan, against the same trial told the
                  block's true place: the median move in x and y
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
O = REPO / 'outputs' / 'sim_t12'; O11 = REPO / 'outputs' / 'sim_t11'
ARMS = [('plain ACT (T10)', 'ResNet-18', O11, ['T10', 'T10b', 'T10s2', 'T10s3']),
        ('ResNet-18 + coordinate (T16)', 'ResNet-18 + coordinate', O, ['T16s1', 'T16s2', 'T16s3']),
        ('ViT-B/16 (T15)', 'ViT-B/16', O, ['T15s1', 'T15s2', 'T15s3']),
        ('vACT+: ViT-B/16 + coordinate (T14)', 'ViT-B/16 + coordinate', O, ['T14s1', 'T14s2', 'T14s3'])]
SETS = [('demo', 'demonstrated places'), ('j10', 'near them (10 mm)'), ('area', 'reset area'), ('stripbox', 'strip by the bowl')]


def trials(d, tag, k):
    """(delivered, lifted) per trial of a set, or None"""
    f = d / ('%s_%s.csv' % (tag, k))
    if not f.exists():
        f = O / ('%s_%s.csv' % (tag, k))
    if not f.exists():
        return None
    R = list(csv.DictReader(open(f)))
    return np.array([int(r['success']) for r in R]), np.array([float(r['max_z']) > 0.03 for r in R])


def first_closings(f, key):
    seen = {}
    for r in csv.DictReader(open(f)):
        seen.setdefault(r[key], r)
    return list(seen.values())


def collect():
    out = {'bowl': {}, 'lift': {}, 'close': {}, 'shift': {}, 'real': {}}
    for name, _, d, tags in ARMS:
        for t in tags:
            for k, _ in SETS:
                r = trials(d, t, k)
                if r is not None:
                    out['bowl'][(t, k)] = r[0]; out['lift'][(t, k)] = r[1]
            f = O / 'closings' / ('closings_sim_%s.csv' % t)
            if f.exists():
                F = first_closings(f, 'trial')
                out['close'][t] = dict(n=len(F), turn=np.abs([float(r['turn_deg']) for r in F]), side=np.abs([float(r['side_mm']) for r in F]),
                                       held=np.array([r['hold'] == 'block' for r in F]), ok=np.array([r['success'] == '1' for r in F]))
            base = O / ('%s_area.npz' % t)
            for k in ('area_dx40', 'area_dy40'):
                g = O / ('%s_%s.npz' % (t, k))
                if base.exists() and g.exists():
                    a, b = np.load(base), np.load(g)
                    out['shift'][(t, k)] = dict(move=1000 * np.median(b['traj'][:, 99, 16:18] - a['traj'][:, 99, 16:18], 0), bowl=int(b['success'].sum()), base=int(a['success'].sum()),
                                                lifted=int((b['traj'][:, :, 14].max(1) > 0.03).sum()))
            h = d / ('%s_real_heldout.log' % t); f = d / ('%s_first_chunk.npz' % t); e = {}
            if h.exists():
                m = re.search(r'mean ([\d.]+) deg', h.read_text(errors='ignore')); e['heldout'] = float(m.group(1)) if m else np.nan
            if f.exists():
                z = np.load(f); G = z['jaws']; held = z['held_out']; end = 1000 * G[:, 1, -1, 0]
                e['reach'] = float(np.median(end)); e['reach_held'] = end[held]
                e['line_rest'] = int((G[:, 3, -1, 2] > 30).sum()); e['line_real'] = int((G[:, 1, -1, 2] > 30).sum())
            out['real'][t] = e
    return out


def report(D):
    rows = []
    for what, lab in (('bowl', 'In the bowl'), ('lift', 'Lifted')):
        print('\n%s, of 49, per run (and the mean):' % lab)
        print('%-36s %s' % ('', ' '.join('%-24s' % s for _, s in SETS)))
        for name, _, d, tags in ARMS:
            cells = []
            for k, _ in SETS:
                n = [int(D[what][(t, k)].sum()) for t in tags if (t, k) in D[what]]
                cells.append('%s (%.1f)' % (', '.join(map(str, n)), np.mean(n)) if n else '-')
                if what == 'bowl':
                    rows += [[name, t, k, int(D[what][(t, k)].sum()), 49] for t in tags if (t, k) in D[what]]
            print('%-36s %s' % (name, ' '.join('%-24s' % c for c in cells)))
    from scipy.stats import mannwhitneyu, wilcoxon
    print('\nAgainst plain ACT, place by place (the share of runs delivering at each of the 49 places):')
    base = ARMS[0]
    for name, _, d, tags in ARMS[1:]:
        for k, lab in SETS:
            a = [D['bowl'][(t, k)] for t in base[3] if (t, k) in D['bowl']]; b = [D['bowl'][(t, k)] for t in tags if (t, k) in D['bowl']]
            if not b:
                continue
            fa, fb = np.mean(a, 0), np.mean(b, 0); p = wilcoxon(fb, fa).pvalue if (fb != fa).any() else 1.0
            u = mannwhitneyu([x.sum() for x in b], [x.sum() for x in a], alternative='two-sided').pvalue
            print('  %-36s %-20s higher at %2d places, lower at %2d (Wilcoxon p = %.2g); run totals, Mann-Whitney p = %.2g' % (name, lab, (fb > fa).sum(), (fb < fa).sum(), p, u))
    print('\nThe first closing of the jaws at the block, reset area (closing_points.py):')
    f = REPO / 'outputs' / 'closing_points' / 'closings_demos.csv'
    if f.exists():
        F = first_closings(f, 'episode'); t = np.abs([float(r['turn_deg']) for r in F]); s = np.abs([float(r['side_mm']) for r in F])
        print('  %-36s %2d of %2d episodes; turn median %4.1f deg, over 30 deg in %2d; block to the side of the jaws, median %4.1f mm' % ('the 49 real demonstrations', len(F), len(F), np.median(t), (t > 30).sum(), np.median(s)))
    for name, _, d, tags in ARMS:
        C = [D['close'][t] for t in tags if t in D['close']]
        if not C:
            continue
        turn = np.concatenate([c['turn'] for c in C]); side = np.concatenate([c['side'] for c in C]); held = np.concatenate([c['held'] for c in C]); ok = np.concatenate([c['ok'] for c in C])
        print('  %-36s closes at the block in %3d of %3d trials (%s), on the block in %3d; turn median %4.1f deg (per run %s), over 30 deg in %3d (%2.0f %%); delivered %4.1f deg, not %4.1f deg; block to the side, median %4.1f mm (per run %s)'
              % (name, len(turn), 49 * len(C), ', '.join(str(c['n']) for c in C), held.sum(), np.median(turn), ', '.join('%.0f' % np.median(c['turn']) for c in C), (turn > 30).sum(), 100 * (turn > 30).mean(),
                 np.median(turn[ok]), np.median(turn[~ok]), np.median(side), ', '.join('%.0f' % np.median(c['side']) for c in C)))
    print('\nTold the block lies 40 mm from where it does (reset area): in the bowl, lifted, and how far the jaws stand at the end of the first plan from where they stand told the truth (median x, y in mm)')
    for name, _, d, tags in ARMS:
        for t in tags:
            s = [('%s: in the bowl %2d (told the truth %2d), lifted %2d, jaws moved by %+5.1f, %+5.1f mm' % (lab, v['bowl'], v['base'], v['lifted'], *v['move']))
                 for k, lab in (('area_dx40', '40 mm off in x'), ('area_dy40', '40 mm off in y')) for v in [D['shift'].get((t, k))] if v]
            if s:
                rows += [[name, t, k, D['shift'][(t, k)]['bowl'], 49] for k in ('area_dx40', 'area_dy40') if (t, k) in D['shift']]
                print('  %-6s %s' % (t, ' | '.join(s)))
    print('\nOn real frames (no arm): action error on the four real episodes no run saw; the first plan from the 49 real first frames (45 of them trained on): how far from the block it ends')
    for name, _, d, tags in ARMS:
        for t in tags:
            e = D['real'].get(t, {})
            if e:
                print('  %-6s held-out action error %5.2f deg | first reach ends %2.0f mm from the block (median of 49), on the four held out %s (mean %2.0f) | jaw line over 30 deg off at the end of the plan: %2d of 49 from the real frames, %2d of 49 from the sim at the rest pose'
                      % (t, e.get('heldout', np.nan), e.get('reach', np.nan), ', '.join('%.0f' % v for v in e.get('reach_held', [])), np.mean(e.get('reach_held', [np.nan])), e.get('line_real', -1), e.get('line_rest', -1)))
    with open(O / 'summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['condition', 'run', 'set', 'in_bowl', 'of']); w.writerows(rows)


def plot(D, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, RULE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    COL = ['#257de0', '#f47230', '#00b894', '#f2a600']; MARK = ['o', 's', '^', 'D']       # one hue and one shape per condition, in this order everywhere
    fig = plt.figure(figsize=(13.4, 8.6), dpi=120); gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.92], hspace=0.62, wspace=0.3, left=0.055, right=0.985, top=0.80, bottom=0.085)

    def style(ax, ylabel):
        ax.tick_params(colors=INK2, labelsize=8.5, length=0); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
        for n, sp in ax.spines.items():
            sp.set_visible(n == 'bottom'); sp.set_color(RULE)
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)

    def dots(ax, x, vals, i, mean=True):
        vals = np.asarray(vals, float); xs = x + (np.arange(len(vals)) - (len(vals) - 1) / 2) * 0.055
        ax.scatter(xs, vals, s=30, marker=MARK[i], color=COL[i], edgecolor='white', linewidth=0.8, zorder=4)
        if mean:
            ax.plot([x - 0.14, x + 0.14], [vals.mean()] * 2, color=COL[i], lw=2, zorder=3, solid_capstyle='round')

    ax = fig.add_subplot(gs[0, :])                       # deliveries, four sets
    for s, (k, lab) in enumerate(SETS):
        for i, (name, _, d, tags) in enumerate(ARMS):
            n = [D['bowl'][(t, k)].sum() for t in tags if (t, k) in D['bowl']]
            if n:
                dots(ax, s + (i - 1.5) * 0.2, n, i)
                ax.text(s + (i - 1.5) * 0.2, max(n) + 2.0, '%.0f' % np.mean(n), ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(range(len(SETS))); ax.set_xticklabels([lab for _, lab in SETS], fontsize=9.5, color=INK); ax.set_xlim(-0.55, len(SETS) - 0.45); ax.set_ylim(0, 53); ax.set_yticks([0, 10, 20, 30, 40, 49])
    style(ax, 'blocks in the bowl, of 49'); ax.set_title('Delivered in the sim, at four sets of 49 block places (a mark per training run, the bar and the number their mean)', loc='left', fontsize=10, color=INK, pad=8)
    h = [plt.Line2D([], [], marker=MARK[i], color=COL[i], lw=0, markersize=6.5, markeredgecolor='white') for i in range(4)]
    fig.legend(h, [a[0] for a in ARMS], loc='upper left', bbox_to_anchor=(0.05, 0.875), ncol=4, frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3, columnspacing=1.8)

    names = ['plain\nACT', 'ResNet-18\n+ coordinate', 'ViT-B/16', 'vACT+']

    def panel(ax, key, ylabel, title, ylim, refs):
        for i, (name, _, d, tags) in enumerate(ARMS):
            v = [np.median(D['close'][t][key]) for t in tags if t in D['close']]
            if v:
                dots(ax, i, v, i)
        for y, lab, side in refs:
            ax.axhline(y, color=RULE, lw=0.9, ls=(0, (4, 3)), zorder=2)
            ax.text(3.46 if side == 'right' else -0.46, y + 0.6, lab, ha=side, va='bottom', fontsize=8, color=INK2)
        ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.5, color=INK); ax.set_xlim(-0.5, 3.5); ax.set_ylim(*ylim); style(ax, ylabel)
        ax.set_title(title, loc='left', fontsize=10, color=INK, pad=8, linespacing=1.35)

    panel(fig.add_subplot(gs[1, 0]), 'side', 'mm (median of a run)', 'Place: how far the block lies to the side\nof the jaws when they first close', (0, 52),
          [(5.7, 'the demonstrations', 'right'), (32, 'half the block\'s length', 'left')])
    panel(fig.add_subplot(gs[1, 1]), 'turn', 'degrees off square (median of a run)', 'Turn: the jaws against the block\'s short side\nwhen they first close', (0, 52),
          [(4.3, 'the demonstrations', 'right'), (45, 'a turn taken at random', 'left')])
    ax = fig.add_subplot(gs[1, 2])                       # the coordinate shift
    for i, (name, _, d, tags) in enumerate(ARMS):
        for j, (k, c) in enumerate((('area_dx40', 0), ('area_dy40', 1))):
            v = [D['shift'][(t, k)]['move'][c] for t in tags if (t, k) in D['shift']]
            if v:
                dots(ax, j + (0.18 if i == 3 else -0.18), v, i)
    ax.axhline(40, color=RULE, lw=0.9, ls=(0, (4, 3)), zorder=2); ax.text(-0.46, 40.6, 'follows the coordinate', ha='left', va='bottom', fontsize=8, color=INK2)
    ax.axhline(0, color=RULE, lw=0.9, zorder=2); ax.text(0.5, -1.4, 'goes by the pictures', ha='center', va='top', fontsize=8, color=INK2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['told 40 mm off in x', 'told 40 mm off in y'], fontsize=8.5, color=INK); ax.set_xlim(-0.5, 1.5); ax.set_ylim(-6, 52); style(ax, 'mm the jaws move that way (median of a run)')
    ax.set_title('Coordinate: told the block lies 40 mm from where\nit does, where the first plan ends', loc='left', fontsize=10, color=INK, pad=8, linespacing=1.35)
    fig.text(0.055, 0.965, 'The ViT-B/16 backbone finds neither the block\'s place nor its turn; the coordinate gives vACT+ the place, not the turn', fontsize=13.5, color=INK, va='top')
    fig.text(0.055, 0.925, 'Four models on T10\'s data and recipe (233 episodes, 80,000 steps), three or four training runs each, in the sim. Lower row: the 49 places of the reset area.',
             fontsize=9.5, color=INK2, va='top')
    fig.text(0.055, 0.018, 'Place and turn: tools/analysis/closing_points.py, first closing of each trial. Coordinate: jaw pads at tick 99 against the same trial told the true place. E34.', fontsize=8, color=INK2)
    fig.savefig(out, facecolor='white'); print('wrote', out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--plot', default=''); a = ap.parse_args()
    D = collect(); report(D)
    if a.plot:
        plot(D, a.plot)


if __name__ == '__main__':
    main()
