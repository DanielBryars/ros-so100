"""Figures of E36 (the paper's experiments in the simulator), drawn by tools/analysis/paper_sim.py --plots <dir>:

  e36_selection.png     two identical blocks, one meant: correct pick, wrong pick, no pick, every model
  e36_grid.png          one block on the 5 x 5 grid: pickup and approach per cell
  e36_probes.png        the two-block vACT+ with the place told off by a known error, and with the blocks close together
  e36_three_blocks.png  three identical blocks, by where the meant one lies, for each way of telling
  e36_cameras.png       vACT+ by camera, one block on the grid's trained region: pickup with the place told off and coarse,
                        the paper's numbers dashed
"""
import numpy as np

import paper_sim as P

INK, INK2, GRID, RULE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
RIGHT, WRONG, NONE = '#257de0', '#d9482b', '#d9d9d9'
GROUPS = [('Trained on one block (E34)', ['T10', 'T16', 'T15', 'T14']),
          ('Trained on two blocks, either one meant', ['T17', 'T19', 'T20', 'T18']),
          ('Told another way, ViT-B/16, two blocks', ['T25', 'T26']),
          ('vACT+ with one camera, two blocks', ['T21', 'T22']),
          ('Sim demonstrations only, two blocks', ['T23', 'T24'])]
SHORT = {'T10': 'plain ACT (ResNet-18)', 'T16': 'ResNet-18 + coordinate', 'T15': 'ViT-B/16', 'T14': 'vACT+ (ViT-B/16 + coordinate)',
         'T17': 'plain ACT (ResNet-18)', 'T19': 'ResNet-18 + coordinate', 'T20': 'ViT-B/16', 'T18': 'vACT+ (ViT-B/16 + coordinate)',
         'T25': 'instruction ("on the left")', 'T26': 'marker in the overhead picture', 'T21': 'wrist camera only', 'T22': 'overhead camera only',
         'T23': 'plain ACT (ResNet-18)', 'T24': 'vACT+ (ViT-B/16 + coordinate)'}
CAMS = [('T18', 'both cameras', '#257de0'), ('T21', 'wrist camera only', '#f47230'), ('T22', 'overhead camera only', '#00b894')]
PAPER_OFF = {'T21': [83, 68, 50], 'T22': [63, 62, 50]}      # the paper: grid pickup, trained region, the place told off by sigma 0, 2, 4 cm (3 seeds)
PAPER_SNAP = {'T21': [82.6, 80.0, 77.4, 72.0, 60.0]}        # the paper: wrist camera only, as trained and snapped to 1, 2, 4, 8 cm


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': RULE, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})
    return plt


def stack(ax, y, v, h=0.62, horizontal=True, labels=True):
    """One stacked bar: correct, wrong, no pick (%), with a surface gap between the parts and the value in each part that has room."""
    at = 0.0
    for val, col, tc in zip(v, (RIGHT, WRONG, NONE), ('white', 'white', INK2)):
        if horizontal:
            ax.barh(y, val, h, left=at, color=col, edgecolor='white', linewidth=1.5)
        else:
            ax.bar(y, val, h, bottom=at, color=col, edgecolor='white', linewidth=1.5)
        if labels and val >= 7:
            ax.text(*((at + val / 2, y) if horizontal else (y, at + val / 2)), '%.0f' % val, ha='center', va='center', color=tc, fontsize=9, fontweight='bold' if tc == 'white' else 'normal')
        at += val


def legend(fig, plt, extra=(), y=0.0, ncol=5):
    from matplotlib.patches import Patch
    h = [Patch(color=RIGHT, label='the meant block picked up'), Patch(color=WRONG, label='another block picked up'), Patch(color=NONE, label='no block picked up')] + list(extra)
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.6)


def selection(res, out):
    plt = setup(); from matplotlib.lines import Line2D
    G = [(t, [k for k in ks if k in res]) for t, ks in GROUPS]; G = [g for g in G if g[1]]; rows = sum(len(g[1]) for g in G) + 0.9 * len(G)
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * rows + 1.5)); y = 0.0; ticks = []; names = []
    for title, ks in G:
        ax.text(0, y - 0.05, title, ha='left', va='center', fontsize=10, fontweight='bold', color=INK); y += 0.9
        for k in ks:
            R = res[k]; v = [np.mean([P.rate(r, lambda x, c=c: x['pick'] == c) for _, r in R]) for c in P.PICK]; stack(ax, y, v)
            ax.plot([P.rate(r, lambda x: x['pick'] == 'correct') for _, r in R], [y + 0.31] * len(R), marker='|', color=INK, markersize=6, markeredgewidth=1.3, linestyle='none', clip_on=False)
            ax.text(103, y, '%.0f %%' % np.mean([P.rate(r, lambda x: x['success']) for _, r in R]), ha='left', va='center', color=INK, fontsize=9.5)
            ticks.append(y); names.append(SHORT[k]); y += 1.0
        y += 0.0
    ax.text(103, -0.05, 'meant block\nin the bowl', ha='left', va='center', color=INK2, fontsize=8.5)
    ax.set_yticks(ticks); ax.set_yticklabels(names, color=INK); ax.set_ylim(y - 0.4, -0.6); ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 25))
    ns = len({x['scene'] for g in G for k in g[1] for _, r in res[k] for x in r})
    ax.set_xlabel('%% of trials (%d scenes, either block meant; mean of the training runs)' % ns); ax.grid(axis='x', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    legend(fig, plt, [Line2D([], [], color=INK, marker='|', linestyle='none', markersize=6, markeredgewidth=1.3, label='each training run (meant block picked up)')], ncol=4)
    fig.suptitle('Two identical blocks, one of them meant: which one is picked up (sim)', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, 0.05, 0.97, 0.96)); fig.savefig(out, dpi=160); plt.close(fig); print('wrote', out)


def grid_maps(grid, out, keys=('T10', 'T14', 'T17', 'T18', 'T21', 'T22')):
    plt = setup(); from matplotlib.colors import LinearSegmentedColormap; from matplotlib.patches import Rectangle, Circle
    res, tc, dens = grid; keys = [k for k in keys if k in res]
    if not keys:
        return
    cmap = LinearSegmentedColormap.from_list('seq', ['#eef4fb', '#9cc3ee', '#257de0', '#0b3d7a']); dx, dy = P.GRID_X[1] - P.GRID_X[0], P.GRID_Y[1] - P.GRID_Y[0]
    arm = {a[0]: a for a in P.ARMS}; fig, axes = plt.subplots(2, len(keys), figsize=(max(2.75 * len(keys) + 0.9, 7.4), 6.9), squeeze=False)
    for j, k in enumerate(keys):
        for i, (key, lab) in enumerate((('pickup', 'picked up'), ('approach', 'jaws within 6 cm'))):
            ax = axes[i][j]; m = P.cell_map(res[k], key)
            for a in range(5):
                for b in range(5):
                    v = m[a, b]; x0, y0 = P.GRID_Y[b] - dy / 2, P.GRID_X[a] - dx / 2
                    ax.add_patch(Rectangle((x0, y0), dy, dx, facecolor='#f3f3f3' if np.isnan(v) else cmap(v / 100.0), edgecolor='white', linewidth=2))
                    ax.text(P.GRID_Y[b], P.GRID_X[a], 'arm' if np.isnan(v) else '%.0f' % v, ha='center', va='center', fontsize=8.5, color=INK2 if np.isnan(v) else 'white' if v > 55 else INK)
                    if tc[a * 5 + b]:
                        ax.plot(x0 + 0.012, y0 + 0.010, marker='o', markersize=2.6, color=INK if np.isnan(v) or v <= 55 else 'white')
            ax.add_patch(Circle((P.BOWL[1], P.BOWL[0]), P.BOWL_R, facecolor='none', edgecolor=INK2, linewidth=1.0)); ax.text(P.BOWL[1], P.BOWL[0], 'bowl', ha='center', va='center', fontsize=8, color=INK2)
            ax.set_xlim(-0.26, P.GRID_Y[-1] + dy / 2 + 0.005); ax.set_ylim(P.GRID_X[-1] + dx / 2 + 0.005, P.GRID_X[0] - dx / 2 - 0.005); ax.set_aspect('equal')
            ax.set_xticks([-0.2, 0.0, 0.2]); ax.set_yticks([0.1, 0.2, 0.3]); ax.tick_params(length=0, labelsize=8); ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title('%s\n%s' % (SHORT[k].split(' (')[0], arm[k][3].replace('two blocks', 'trained on two blocks').replace('one block', 'trained on one block')), fontsize=9, loc='left', color=INK)
            whole = np.mean([100 * r[key].mean() for _, r in res[k]]); inr = np.mean([100 * r[key][tc[r['cell']]].mean() for _, r in res[k]])
            ax.set_xlabel('%s: %.0f %% (trained region %.0f %%)' % (lab, whole, inr), fontsize=8.5, color=INK)
            if j == 0:
                ax.set_ylabel('x, away from the robot (m)', fontsize=8.5)
    fig.suptitle('One block on a 5 x 5 grid (sim): % of the 20 trials a cell, mean of the runs', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.text(0.02, 0.012, 'Seen from above as the overhead camera sees it: y, the robot\'s left, to the right (m).\nDot: a cell with at least five training places within 40 mm. "arm": the resting arm lies there, no trials.', fontsize=8.5, color=INK2, va='bottom')
    fig.tight_layout(rect=(0, 0.06, 1, 0.95)); fig.savefig(out, dpi=160); plt.close(fig); print('wrote', out)


def probes(d, out):
    plt = setup(); arm = {a[0]: a for a in P.ARMS}; panels = []          # a panel: (title, x label, [(tick label, [correct, wrong, none], correct of each run or None)])

    def by_runs(stems):
        pts = [(x, P.runs(d, arm['T18'], s, P.many)) for x, s in stems]
        return [('%g' % x, [np.mean([P.rate(r, lambda t, c=c: t['pick'] == c) for _, r in R]) for c in P.PICK], [P.rate(r, lambda t: t['pick'] == 'correct') for _, r in R]) for x, R in pts if R]
    b = by_runs([(0, 'two100')] + [(n, 'noise%d' % n) for n in (1, 2, 5, 10, 20)])
    if len(b) > 1:
        panels.append(('The place told is off', 'error of the place told: sigma in x and in y (cm)', b))
    N = P.noise_trials(d, arm['T18'])
    if N is not None:
        b = [(lo, hi, (N['err'] >= lo) & (N['err'] < hi)) for lo, hi in P.ERR_BINS]
        panels.append(('The same trials by the error itself', 'place told to the meant block (mm); all sigma and runs pooled',
                       [('%d-%d' % (1000 * lo, 1000 * hi) if hi < 9 else 'over %d' % (1000 * lo), [100 * (N['pick'][m] == c).mean() for c in P.PICK], None) for lo, hi, m in b if m.sum()]))
    b = by_runs([(c, 'prox%d' % c) for c in (4, 6, 8, 10, 12, 15)])
    if len(b) > 1:
        panels.append(('The two blocks lie close together', 'centre to centre (cm)', b))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels) + 0.4, 4.3), sharey=True, squeeze=False)
    for ax, (title, xl, pts) in zip(axes[0], panels):
        xs = range(len(pts))
        for i, (_, v, each) in enumerate(pts):
            stack(ax, i, v, horizontal=False)
            if each:
                ax.plot([i + 0.36] * len(each), each, marker='_', color=INK, markersize=7, markeredgewidth=1.2, linestyle='none')
        ax.set_xticks(list(xs)); ax.set_xticklabels([p[0] for p in pts], color=INK, fontsize=8.5 if len(pts) > 6 else 9.5); ax.set_xlabel(xl); ax.set_title(title, loc='left', fontsize=10.5, color=INK)
        ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25)); ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    axes[0][0].set_ylabel('% of trials, mean of three training runs')
    from matplotlib.lines import Line2D
    legend(fig, plt, [Line2D([], [], color=INK, marker='_', linestyle='none', markersize=7, label='each training run')], ncol=4)
    fig.suptitle('vACT+ trained on two blocks: what the place told is worth (sim)', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, 0.07, 1, 0.94)); fig.savefig(out, dpi=160); plt.close(fig); print('wrote', out)


def three(d, out):
    plt = setup(); arm = {a[0]: a for a in P.ARMS}; from act_io import prompt_for
    S = [(k, P.runs(d, arm[k], 'three', P.many)) for k in ('T18', 'T25', 'T26')]; S = [(k, R) for k, R in S if R]
    if not S:
        return
    role = lambda x: prompt_for((float(x['row'][x['meant'] + 'x']), float(x['row'][x['meant'] + 'y'])), [(float(x['row'][o + 'x']), float(x['row'][o + 'y'])) for o in 'abc' if o != x['meant']]).split()[-1]      # noqa: E731
    wide = len(S) >= 3          # with fewer panels the title and the legend need more room than the panels give
    fig, axes = plt.subplots(1, len(S), figsize=(max(3.5 * len(S) + 0.6, 7.2), 4.3 if wide else 4.7), sharey=True, squeeze=False)
    for ax, (k, R) in zip(axes[0], S):
        for i, w in enumerate(('left', 'middle', 'right')):
            sub = [[x for x in r if role(x) == w] for _, r in R]
            stack(ax, i, [np.mean([P.rate(r, lambda t, c=c: t['pick'] == c) for r in sub]) for c in P.PICK], horizontal=False)
            ax.plot([i + 0.36] * len(sub), [P.rate(r, lambda t: t['pick'] == 'correct') for r in sub], marker='_', color=INK, markersize=7, markeredgewidth=1.2, linestyle='none')
        ax.set_xticks(range(3)); ax.set_xticklabels(['left of both', 'between', 'right of both'], color=INK); ax.set_title({'T18': 'told its place (vACT+)', 'T25': 'told in words', 'T26': 'marked in the picture'}[k], loc='left', fontsize=10.5, color=INK)
        ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25)); ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    axes[0][0].set_ylabel('% of trials, mean of three training runs'); axes[0][len(S) // 2].set_xlabel('where the meant block lies among the three (by y)')
    from matplotlib.lines import Line2D
    legend(fig, plt, [Line2D([], [], color=INK, marker='_', linestyle='none', markersize=7, label='each training run')], ncol=4 if wide else 2)
    fig.suptitle('Three identical blocks, trained on two: which one is picked up (sim)', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, 0.07 if wide else 0.13, 1, 0.94)); fig.savefig(out, dpi=160); plt.close(fig); print('wrote', out)


def cameras(d, out):
    """vACT+ by camera on the grid's trained region: pickup against the error and against the coarseness of the place told."""
    plt = setup(); arm = {a[0]: a for a in P.ARMS}; tc, _ = P.trained_cells(); from matplotlib.lines import Line2D
    val = lambda k, s: [100 * r['pickup'][tc[r['cell']]].mean() for _, r in P.runs(d, arm[k], s, P.one)]      # noqa: E731   one value a run
    have = [c for c in CAMS if val(c[0], 'gridnoise2')]
    if len(have) < 2:
        return
    panels = [('The place told is off', 'error of the place told: sigma in x and in y (cm)', [('0', 'grid10'), ('2', 'gridnoise2'), ('4', 'gridnoise4')], PAPER_OFF),
              ('The place told is coarse', 'the place told snapped to a grid of (cm)', [('as trained', 'grid10'), ('1', 'gridsnap1'), ('2', 'gridsnap2'), ('4', 'gridsnap4'), ('8', 'gridsnap8')], PAPER_SNAP)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True, gridspec_kw={'width_ratios': [3, 5]})
    for ax, (title, xl, pts, paper) in zip(axes, panels):
        for j, (k, _, col) in enumerate(have):
            V = [val(k, s) for _, s in pts]; at = [i + 0.07 * (j - (len(have) - 1) / 2) for i in range(len(pts))]; ok = [i for i, v in enumerate(V) if v]
            for i in ok:
                ax.plot([at[i]] * 2, [min(V[i]), max(V[i])], color=col, linewidth=1.3, solid_capstyle='butt', zorder=2)
            ax.plot([at[i] for i in ok], [np.mean(V[i]) for i in ok], color=col, linewidth=2, marker='o', markersize=6.5, markeredgecolor='white', markeredgewidth=1.2, zorder=3)
            if k in paper:
                ax.plot(at[:len(paper[k])], paper[k], color=col, linewidth=1.4, linestyle=(0, (4, 3)), marker='o', markersize=5.5, markerfacecolor='white', markeredgewidth=1.3, zorder=2.5)
        ax.set_xticks(range(len(pts))); ax.set_xticklabels([p[0] for p in pts], color=INK); ax.set_xlim(-0.4, len(pts) - 0.6); ax.set_xlabel(xl); ax.set_title(title, loc='left', fontsize=10.5, color=INK)
        ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25)); ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    axes[0].set_ylabel('% of trials with the block picked up')
    h = [Line2D([], [], color=col, linewidth=2, marker='o', markersize=6.5, markeredgecolor='white', markeredgewidth=1.2, label=lab) for _, lab, col in have] + [
        Line2D([], [], color=INK2, linewidth=1.3, label='bar: lowest to highest training run'),
        Line2D([], [], color=INK2, linewidth=1.4, linestyle=(0, (4, 3)), marker='o', markersize=5.5, markerfacecolor='white', markeredgewidth=1.3, label='the paper, same colour')]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.075), ncol=len(h), frameon=False, fontsize=9, handlelength=2.4, columnspacing=1.6)
    fig.text(0.02, 0.008, 'Trained region: the 12 grid cells with at least five training places within 40 mm; 10 trials a cell and run, mean of the training runs.\nThe paper: its trained-region grid, 15 trials a cell, 3 seeds.',
             fontsize=8, color=INK2, va='bottom')
    fig.suptitle('vACT+ by camera, one block on the grid: what a wrong or a coarse place told costs (sim)', x=0.02, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=(0, 0.14, 1, 0.94)); fig.savefig(out, dpi=160); plt.close(fig); print('wrote', out)


def draw(d, out, res, grid):
    out.mkdir(parents=True, exist_ok=True)
    if res:
        selection(res, out / 'e36_selection.png')
    if grid:
        grid_maps(grid, out / 'e36_grid.png')
    probes(d, out / 'e36_probes.png'); three(d, out / 'e36_three_blocks.png'); cameras(d, out / 'e36_cameras.png')
