"""Two blocks on the mat, one of them meant (E36): collate the sim scores of every model.

    .venv-train/Scripts/python.exe tools/analysis/two_block.py [--dir outputs/two_block] [--plot outputs/two_block/e36_two_blocks.png]

Reads, per run <tag>, what outputs/two_block/eval2.sh leaves in --dir:
  <tag>_two.csv     tools/sim_policy_eval.py --second area: 49 scenes, block A at the reset-area places of E27/E34,
                    block B at random in the same area. A run with the coordinate token: 98 trials, each scene told
                    A's place and told B's. A run without: 49 trials, nothing told.
  <tag>_a.csv, <tag>_b.csv   the same places with one block alone (--alone a | b), where they were run. For the runs
                    of E34, block A alone is their reset-area set (outputs/sim_t12, outputs/sim_t11).

How a run is scored. A trial is one scene and one block that is meant. Right: the meant block is in the bowl; wrong:
the other one is; none: neither. A run with the coordinate is told the meant block's place. A run without is given
nothing, so its one trial per scene stands for both meanings: the block it delivers is the right one for one of them
and the wrong one for the other. Its right and wrong counts are therefore equal by construction, and half of what it
delivers is the most it can get right.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
O12 = REPO / 'outputs' / 'sim_t12'; O11 = REPO / 'outputs' / 'sim_t11'
BOWL = np.array([0.262, -0.168]); REST_JAWS = np.array([0.147, -0.006])
# (name, short name, trained on, coordinate?, runs, where block A alone was scored (None: --dir))
ARMS = [('plain ACT (T10)', 'plain ACT', 'one block', False, ['T10', 'T10b', 'T10s2', 'T10s3'], O12),
        ('ResNet-18 + coordinate (T16)', 'ResNet-18\n+ coordinate', 'one block', True, ['T16s1', 'T16s2', 'T16s3'], O12),
        ('ViT-B/16 (T15)', 'ViT-B/16', 'one block', False, ['T15s1', 'T15s2', 'T15s3'], O12),
        ('vACT+ (T14)', 'vACT+', 'one block', True, ['T14s1', 'T14s2', 'T14s3'], O12),
        ('plain ACT (T17)', 'plain ACT', 'two blocks', False, ['T17s1', 'T17s2', 'T17s3'], None),
        ('ResNet-18 + coordinate (T19)', 'ResNet-18\n+ coordinate', 'two blocks', True, ['T19s1', 'T19s2', 'T19s3'], None),
        ('ViT-B/16 (T20)', 'ViT-B/16', 'two blocks', False, ['T20s1', 'T20s2', 'T20s3'], None),
        ('vACT+ (T18)', 'vACT+', 'two blocks', True, ['T18s1', 'T18s2', 'T18s3'], None)]


def read(f):
    if not Path(f).exists():
        return None
    with open(f, newline='') as h:
        return list(csv.DictReader(h))


def trials(rows):
    """One entry per scene and meant block: (scene, meant, outcome, row). A run that was told nothing gives two per row."""
    out = []
    for r in rows:
        for m in ('a', 'b') if r['told'] == '-' else (r['told'],):
            took = r['in_bowl']; o = 'right' if took == m else 'none' if not took else 'both' if took == 'ab' else 'wrong'
            out.append((int(r['scene']), m, o, r))
    return out


def first(r, key, m):
    """Was the block touched or lifted first the meant one? 'right', 'wrong', 'none'"""
    v = r[key]
    return 'none' if not v else 'right' if v == m else 'wrong' if len(v) == 1 else 'both'


def alone(d, tag, where_a):
    """Delivered or not, per trial, with one block alone at A's 49 places and at B's: [list or None, list or None]"""
    fa = [f for f in (d / ('%s_a.csv' % tag), O12 / ('%s_area.csv' % tag), O11 / ('%s_area.csv' % tag)) if f.exists() and (where_a or f.parent == d)]
    out = []
    for f in (fa[0] if fa else None, d / ('%s_b.csv' % tag)):
        rows = read(f) if f else None
        out.append(None if rows is None else [int(r['success']) for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(REPO / 'outputs' / 'two_block')); ap.add_argument('--plot', default='')
    a = ap.parse_args(); d = Path(a.dir); summary = []
    print('Two blocks, 49 scenes, each with either block meant (98 trials a run). Per run in brackets.\n')
    print('%-32s %-10s | %-28s | %-22s | %-22s | %s' % ('model', 'trained on', 'right block in the bowl', 'wrong block', 'neither', 'one block alone, same 98 places'))
    for name, short, data, coord, tags, where_a in ARMS:
        per = []; al = []
        for t in tags:
            rows = read(d / ('%s_two.csv' % t))
            if rows is None:
                continue
            tr = trials(rows); c = {o: sum(x[2] == o for x in tr) for o in ('right', 'wrong', 'both', 'none')}; assert len(tr) == 98, (t, len(tr))
            A = alone(d, t, where_a); per.append((t, c, tr, rows, A))
        if not per:
            continue
        fmt = lambda k: '%4.1f (%s)' % (np.mean([p[1][k] for p in per]), ', '.join(str(p[1][k]) for p in per))      # noqa: E731
        als = [(sum(p[4][0]) + sum(p[4][1])) if p[4][0] and p[4][1] else None for p in per]
        print('%-32s %-10s | %-28s | %-22s | %-22s | %s' % (name, data, fmt('right'), fmt('wrong'), fmt('none'),
              ('%4.1f (%s)' % (np.mean(als), ', '.join(map(str, als)))) if all(v is not None for v in als) else '-') + ('   both: %s' % fmt('both') if any(p[1]['both'] for p in per) else ''))
        summary.append(dict(name=name, short=short, data=data, coord=coord, per=per, alone=als))

    print('\nWhich block is touched first and lifted first (of 98; the meant one / the other one / neither):')
    for s in summary:
        for key, lab in (('touched_first', 'touched'), ('lifted_first', 'lifted')):
            v = [[sum(first(r, key, m) == o for _, m, _, r in p[2]) for o in ('right', 'wrong', 'none')] for p in s['per']]
            print('  %-32s %-10s %-8s %s   mean %s' % (s['name'], s['data'], lab, '  '.join('%d/%d/%d' % tuple(x) for x in v), ' / '.join('%.1f' % m for m in np.mean(v, 0))))

    print('\nWith the meant block alone on the mat against with the other block there, trial by trial (runs with their one-block controls):')
    for s in summary:
        n = np.zeros((2, 2), int)
        for t, c, tr, rows, A in s['per']:
            if not (A[0] and A[1]):
                continue
            for scene, m, o, r in tr:
                n[A['ab'.index(m)][scene - 1], int(o == 'right')] += 1
        if n.sum():
            print('  %-32s %-10s alone and with two %3d | alone only %3d | with two only %3d | neither %3d' % (s['name'], s['data'], n[1, 1], n[1, 0], n[0, 1], n[0, 0]))

    print('\nRuns told nothing: which of the two blocks they deliver (scenes; per run summed):')
    for s in [s for s in summary if not s['coord']]:
        rows = [r for p in s['per'] for r in p[3]]; took = [r for r in rows if r['in_bowl'] in ('a', 'b')]
        def nearer(r, ref):
            da = math.dist((float(r['ax']), float(r['ay'])), ref); db = math.dist((float(r['bx']), float(r['by'])), ref)
            return 'a' if da < db else 'b'
        print('  %-32s %-10s delivered in %d of %d scenes: block A %d, block B %d; the one nearer the resting jaws %d, the one nearer the bowl %d, the one further out in x %d, the one at larger y %d' % (
            s['name'], s['data'], len(took), len(rows), sum(r['in_bowl'] == 'a' for r in took), sum(r['in_bowl'] == 'b' for r in took),
            sum(r['in_bowl'] == nearer(r, REST_JAWS) for r in took), sum(r['in_bowl'] == nearer(r, BOWL) for r in took),
            sum(r['in_bowl'] == ('a' if float(r['ax']) > float(r['bx']) else 'b') for r in took), sum(r['in_bowl'] == ('a' if float(r['ay']) > float(r['by']) else 'b') for r in took)))

    print('\nBy how far apart the two blocks lie (right of trials; all runs of a model):')
    for s in summary:
        tr = [x for p in s['per'] for x in p[2]]; sep = np.array([float(x[3]['sep_mm']) for x in tr]); ok = np.array([x[2] == 'right' for x in tr]); wr = np.array([x[2] == 'wrong' for x in tr])
        cut = [(90, 120), (120, 160), (160, 400)]
        print('  %-32s %-10s %s' % (s['name'], s['data'], '   '.join('%d to %d mm: right %d, wrong %d of %d' % (lo, hi, ok[(sep >= lo) & (sep < hi)].sum(), wr[(sep >= lo) & (sep < hi)].sum(), ((sep >= lo) & (sep < hi)).sum()) for lo, hi in cut)))

    print('\nThe other block: pushed more than 10 mm in trials that delivered the right one / in all trials (told runs):')
    for s in [s for s in summary if s['coord']]:
        tr = [x for p in s['per'] for x in p[2]]
        mv = [float(r[{'a': 'b', 'b': 'a'}[m] + '_moved']) > 0.010 for _, m, o, r in tr]
        print('  %-32s %-10s %d of %d / %d of %d' % (s['name'], s['data'], sum(v for v, x in zip(mv, tr) if x[2] == 'right'), sum(x[2] == 'right' for x in tr), sum(mv), len(tr)))

    if a.plot:
        plot(summary, a.plot)


def plot(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, RULE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    RIGHT, WRONG, NONE = '#257de0', '#d9482b', '#d9d9d9'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': RULE, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
    groups = [g for g in ('one block', 'two blocks') if any(s['data'] == g for s in summary)]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.6 * len(groups) + 0.6, 4.6), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        S = [s for s in summary if s['data'] == g]
        for i, s in enumerate(S):
            m = {k: np.mean([p[1][k] for p in s['per']]) / 98 * 100 for k in ('right', 'wrong', 'both', 'none')}
            ax.bar(i, m['right'], 0.62, color=RIGHT, edgecolor='white', linewidth=1.5)
            ax.bar(i, m['wrong'] + m['both'], 0.62, bottom=m['right'], color=WRONG, edgecolor='white', linewidth=1.5)
            ax.bar(i, m['none'], 0.62, bottom=m['right'] + m['wrong'] + m['both'], color=NONE, edgecolor='white', linewidth=1.5)
            ax.text(i, m['right'] / 2, '%.0f %%' % m['right'], ha='center', va='center', color='white', fontsize=10, fontweight='bold')
            if m['wrong'] + m['both'] >= 6:
                ax.text(i, m['right'] + (m['wrong'] + m['both']) / 2, '%.0f %%' % (m['wrong'] + m['both']), ha='center', va='center', color='white', fontsize=10, fontweight='bold')
            for p in s['per']:
                ax.plot(i + 0.36, p[1]['right'] / 98 * 100, marker='_', color=INK, markersize=7, markeredgewidth=1.2, linestyle='none')
            if all(v is not None for v in s['alone']):
                ax.plot([i - 0.31, i + 0.31], [np.mean(s['alone']) / 98 * 100] * 2, color=INK, linewidth=1.4, linestyle=(0, (4, 2)))
        ax.set_xticks(range(len(S))); ax.set_xticklabels([s['short'] for s in S], color=INK)
        ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25)); ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
        ax.set_title('trained on %s' % ('one block (E34)' if g == 'one block' else 'two blocks, either one meant'), loc='left', fontsize=10.5, color=INK)
    axes[0][0].set_ylabel('% of 98 trials (49 scenes x either block meant)')
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=RIGHT, label='the meant block in the bowl'), Patch(color=WRONG, label='the other block in the bowl'), Patch(color=NONE, label='neither'),
                        Line2D([], [], color=INK, linestyle=(0, (4, 2)), linewidth=1.4, label='the meant block alone on the mat'), Line2D([], [], color=INK, marker='_', linestyle='none', markersize=7, label='each training run')],
               loc='lower center', ncol=5, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    fig.suptitle('Two identical blocks, one of them meant: which one ends in the bowl (sim)', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, 0.07, 1, 0.94)); fig.savefig(out, dpi=160); print('wrote', out)


if __name__ == '__main__':
    main()
