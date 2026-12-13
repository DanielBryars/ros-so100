"""The paper's experiments in this pipeline's simulator (E36): every score collated into the paper's tables.

    .venv-train/Scripts/python.exe tools/analysis/paper_sim.py [--dir outputs/two_block] [--plots outputs/two_block] [--only two|grid|probes]

Reads what outputs/two_block/pq.sh leaves in --dir for each run <tag> (tools/sim_policy_eval.py, --csv and --traj):
  <tag>_two100    two blocks, 100 scenes (the first 49 are E36's first set, <tag>_two): block A at the reset-area places
                  of E27/E34, block B at random in the same area. A run that is told which block (coordinate,
                  instruction or marker) does each scene twice, 200 trials; one that is told nothing does it once.
  <tag>_a100, <tag>_b100     the same places with one block alone
  <tag>_grid      one block at the 23 cells of the 5 x 5 grid that can hold one, 20 trials a cell
  <tag>_noise<cm>, _redtold, _redother, _prox<cm>, _three, _side, _most, _grid10, _gridnoise<cm>, _gridsnap<cm>   the probes

Scored as the paper scores (its appendix on outcome definitions), from the blocks' heights in the trajectory file:
  correct pick   the block that is meant is the first to rise above 5 cm        wrong pick   another block is
  no pick        no block rises above 5 cm                                       both         two rise at the same tick (counted wrong)
  task success   the block that is meant ends in the bowl
  pickup (grid)  the block rises above 5 cm      approach (grid)   the jaw pads' midpoint comes within 6 cm of the block
  where the jaws go (two blocks)   the same 6 cm, to the meant block and to the nearest other one, each block followed where it goes
  each block meant in turn         a told run does every scene twice; the two trials differ only in what is told, so how far
                                   apart the jaws are after the first plan (100 actions from the first look) is what the telling does
A run that is told nothing gives one trial per scene, which stands for both meanings: its correct and wrong picks are
equal by construction. Means are over training runs, +- the sample standard deviation over runs.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools' / 'training'))
BOWL = np.array([0.262, -0.168]); BOWL_R = 0.075
GRID_X = np.linspace(0.10, 0.34, 5); GRID_Y = np.linspace(-0.06, 0.28, 5)
ONE = ['danbhf/so100_real_teleop_v0_clean', 'danbhf/so100_sim_replay_teleop_v0', 'danbhf/so100_sim_replay_teleop_v0_turned']
# (key, model, told by, trained on, runs)
ARMS = [('T10', 'plain ACT', '', 'one block', ['T10', 'T10b', 'T10s2', 'T10s3']),
        ('T16', 'ResNet-18 + coordinate', 'coordinate', 'one block', ['T16s1', 'T16s2', 'T16s3']),
        ('T15', 'ViT-B/16', '', 'one block', ['T15s1', 'T15s2', 'T15s3']),
        ('T14', 'vACT+', 'coordinate', 'one block', ['T14s1', 'T14s2', 'T14s3']),
        ('T17', 'plain ACT', '', 'two blocks', ['T17s1', 'T17s2', 'T17s3']),
        ('T19', 'ResNet-18 + coordinate', 'coordinate', 'two blocks', ['T19s1', 'T19s2', 'T19s3']),
        ('T20', 'ViT-B/16', '', 'two blocks', ['T20s1', 'T20s2', 'T20s3']),
        ('T18', 'vACT+', 'coordinate', 'two blocks', ['T18s1', 'T18s2', 'T18s3']),
        ('T25', 'ViT-B/16 + instruction', 'instruction', 'two blocks', ['T25s1', 'T25s2', 'T25s3']),
        ('T26', 'ViT-B/16 + marker', 'marker', 'two blocks', ['T26s1', 'T26s2', 'T26s3']),
        ('T21', 'vACT+, wrist camera only', 'coordinate', 'two blocks', ['T21s1', 'T21s2', 'T21s3']),
        ('T22', 'vACT+, overhead camera only', 'coordinate', 'two blocks', ['T22s1', 'T22s2', 'T22s3']),
        ('T23', 'plain ACT, sim data only', '', 'two blocks, sim only', ['T23s1', 'T23s2', 'T23s3']),
        ('T24', 'vACT+, sim data only', 'coordinate', 'two blocks, sim only', ['T24s1', 'T24s2', 'T24s3'])]
PICK = ('correct', 'wrong', 'none')
KEEP_ALL = False      # --keep-all: also count the trials that settled() leaves out
LEFT = {}             # (tag, stem) -> (trials left out, trials, scenes or trial numbers left out)


def read(f):
    if not Path(f).exists():
        return None
    with open(f, newline='') as h:
        return list(csv.DictReader(h))


def ms(v, fmt='%5.1f'):
    """mean +- sample sd over runs, and the runs"""
    v = [float(x) for x in v]
    return (fmt + ' +- %4.1f (%s)') % (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, ', '.join('%.0f' % x for x in v))


def settled(row0, places):
    """False if a block does not lie where it was put when the trial begins. The scene sampler can put a block against the
    resting arm; the block is then pushed (in one scene thrown 0.7 m up) while the scene settles, before the policy sees
    anything, and its place as told is no longer where it lies. Found on 13 Dec: 8 of the 100 two-block scenes (the same 8
    for every model: blocks put at x 0.17 to 0.19, y -0.03 to 0.02). Every other block lies within 0.1 mm of its place."""
    for k, (x, y) in enumerate(places):
        c = 12 if k == 0 else 19 + 4 * (k - 1)
        if math.hypot(row0[c] - x, row0[c + 1] - y) > 0.001 or abs(row0[c + 2] - 0.0095) > 0.001:
            return False
    return True


def many(d, tag, stem):
    """The trials of a run with two or three blocks, one per scene and block that is meant:
    dict(scene, meant, pick, picked, took, success, end, sep, row, reach, reach_other, first); reach: the nearest the jaw pads'
    midpoint comes to the meant block (m, the block followed where it goes), reach_other: to the nearest other block;
    first: where the pads' midpoint is at tick 99, the end of the first plan (made from the first look alone)."""
    rows = read(d / ('%s_%s.csv' % (tag, stem)))
    if rows is None or not (d / ('%s_%s.npz' % (tag, stem))).exists():
        return None
    tj = np.load(d / ('%s_%s.npz' % (tag, stem)))['traj']; nb = (tj.shape[2] - 15) // 4; L = 'abc'[:nb]      # read once: every z['traj'] unpacks the file again
    Z = np.nan_to_num(tj[:, :, [14] + [21 + 4 * k for k in range(nb - 1)]], nan=0.0); assert len(Z) == len(rows), (tag, stem)
    out = []; left = []
    for i, r in enumerate(rows):
        if not KEEP_ALL and not settled(tj[i, 0], [(float(r[m + 'x']), float(r[m + 'y'])) for m in L]):
            left.append(int(r['scene'])); continue
        up = [int(np.argmax(Z[i, :, k] > 0.05)) if Z[i, :, k].max() > 0.05 else -1 for k in range(nb)]; t = [u for u in up if u >= 0]
        picked = ''.join(L[k] for k in range(nb) if t and up[k] == min(t)); took = r['in_bowl']
        near = {L[k]: float(np.nanmin(np.linalg.norm(tj[i, :, 16:19] - tj[i, :, (12 if k == 0 else 15 + 4 * k):(15 if k == 0 else 18 + 4 * k)], axis=1))) for k in range(nb)}
        for m in (L if r['told'] == '-' else r['told']):
            pick = 'none' if not picked else 'correct' if picked == m else 'wrong'
            x1, y1, z1, mz = (float(r['%s_%s' % (m, c)]) for c in ('x1', 'y1', 'z1', 'max_z')); far = math.hypot(x1 - BOWL[0], y1 - BOWL[1])
            end = 'in the bowl' if m in took else 'never picked up' if mz <= 0.05 else 'still held or up' if z1 >= 0.03 else 'dropped on the way' if far > 0.12 else 'missed the bowl'
            out.append(dict(scene=int(r['scene']), meant=m, pick=pick, picked=picked, took=took, success=m in took, wrong_in_bowl=bool(took) and m not in took, end=end,
                            sep=float(r['sep_mm']), row=r, told=r['told'] != '-', reach=near[m], reach_other=min(v for o, v in near.items() if o != m), first=tj[i, 99, 16:19].astype(float)))
    LEFT[(tag, stem)] = (len(left), len(rows), sorted(set(left)))
    return out


def rate(tr, f):
    return 100.0 * sum(bool(f(x)) for x in tr) / max(1, len(tr))


def one(d, tag, stem):
    """The trials of a one-block run: arrays x0, y0, pickup, approach, success, cell (index into the 25 cells, x outermost)."""
    rows = read(d / ('%s_%s.csv' % (tag, stem)))
    if rows is None:
        return None
    x0 = np.array([float(r['x0']) for r in rows]); y0 = np.array([float(r['y0']) for r in rows]); out = dict(x0=x0, y0=y0, n=len(rows))
    out['pickup'] = np.array([float(r['max_z']) > 0.05 for r in rows]); out['success'] = np.array([int(r['success']) == 1 for r in rows])
    f = d / ('%s_%s.npz' % (tag, stem)); ok = np.ones(len(rows), bool)
    if f.exists():
        t = np.load(f)['traj']; out['approach'] = np.nanmin(np.linalg.norm(t[:, :, 16:19] - t[:, :, 12:15], axis=2), axis=1) < 0.06
        if not KEEP_ALL:
            ok = np.array([settled(t[i, 0], [(x0[i], y0[i])]) for i in range(len(rows))])
    out['cell'] = np.argmin(np.abs(x0[:, None] - GRID_X[None]), 1) * 5 + np.argmin(np.abs(y0[:, None] - GRID_Y[None]), 1)
    LEFT[(tag, stem)] = (int((~ok).sum()), len(rows), [int(i) + 1 for i in np.flatnonzero(~ok)])
    out = {k: (v[ok] if isinstance(v, np.ndarray) else v) for k, v in out.items()}; out['n'] = int(ok.sum())
    return out


def trained_cells():
    """The cells of the grid with at least five training places within 40 mm of their centre (all 233 one-block places)."""
    t = json.loads((REPO / 'tools/training/block_xy.json').read_text()); P = np.array([v for r in ONE for v in t[r]['xy'].values()])
    n = np.array([[(np.hypot(P[:, 0] - x, P[:, 1] - y) < 0.04).sum() for y in GRID_Y] for x in GRID_X])
    return n.reshape(-1) >= 5, n


def runs(d, arm, stem, loader):
    return [(t, r) for t, r in ((t, loader(d, t, stem)) for t in arm[4]) if r is not None]


def table_two(d, stem='two100', title=None, arms=ARMS, fallback='two'):
    print('\n' + (title or 'Two identical blocks, one of them meant (%s): %% of trials' % stem))
    print('  %-30s %-21s %-11s | %-28s | %-28s | %-28s | %-28s | %s' % ('model', 'trained on', 'told by', 'correct pick', 'wrong pick', 'no pick', 'task success', 'picks that are the meant block'))
    res = {}
    for arm in arms:
        R = runs(d, arm, stem, many) or (runs(d, arm, fallback, many) if fallback else [])
        if not R:
            continue
        n = len(R[0][1]); c = sum(sum(x['pick'] == 'correct' for x in r) for _, r in R); w = sum(sum(x['pick'] == 'wrong' for x in r) for _, r in R)
        print('  %-30s %-21s %-11s | %-28s | %-28s | %-28s | %-28s | %s' % (
            arm[1], arm[3], arm[2] or 'nothing', *[ms([rate(r, lambda x, k=k: x['pick'] == k) for _, r in R]) for k in PICK], ms([rate(r, lambda x: x['success']) for _, r in R]),
            ('%d of %d = %.1f %%' % (c, c + w, 100.0 * c / max(1, c + w))) if arm[2] else 'half, by construction') + ('   [n = %d a run]' % n if n != 200 else ''))
        res[arm[0]] = R
    return res


def detail_two(res):
    print('\nBy which block is meant (A: the reset-area place; B: the second block), correct / wrong pick %, told runs:')
    for arm in ARMS:
        if arm[0] in res and arm[2]:
            R = res[arm[0]]
            print('  %-30s %-21s A: %s / %s    B: %s / %s' % (arm[1], arm[3], *[ms([rate([x for x in r if x['meant'] == m], lambda x, k=k: x['pick'] == k) for _, r in R], '%4.1f') for m in 'ab' for k in ('correct', 'wrong')]))
    print('\nHow the trials end for the block that is meant (%, all runs of a model): in the bowl | never picked up | dropped on the way | missed the bowl | still held or up;  the wrong block in the bowl')
    ends = ('in the bowl', 'never picked up', 'dropped on the way', 'missed the bowl', 'still held or up')
    for arm in ARMS:
        if arm[0] in res:
            tr = [x for _, r in res[arm[0]] for x in r]
            print('  %-30s %-21s %s;  %4.1f' % (arm[1], arm[3], ' | '.join('%4.1f' % rate(tr, lambda x, e=e: x['end'] == e) for e in ends), rate(tr, lambda x: x['wrong_in_bowl'])))
    print('\nRuns told nothing: of the scenes where a block is picked, the one at larger y (the robot\'s left) / the one nearer the bowl:')
    for arm in ARMS:
        if arm[0] in res and not arm[2]:
            rows = {(t, x['scene']): x for t, r in res[arm[0]] for x in r if x['picked'] in ('a', 'b')}.values()
            ly = sum(x['picked'] == ('a' if float(x['row']['ay']) > float(x['row']['by']) else 'b') for x in rows)
            nb = sum(x['picked'] == ('a' if math.hypot(float(x['row']['ax']) - BOWL[0], float(x['row']['ay']) - BOWL[1]) < math.hypot(float(x['row']['bx']) - BOWL[0], float(x['row']['by']) - BOWL[1]) else 'b') for x in rows)
            print('  %-30s %-21s %d and %d of %d' % (arm[1], arm[3], ly, nb, len(rows)))


def table_alone(d, res):
    print('\nThe same places with one block alone on the mat: in the bowl % (A places, B places), against task success with two blocks:')
    for arm in ARMS:
        A = runs(d, arm, 'a100', one); B = runs(d, arm, 'b100', one)
        if A and B and arm[0] in res and len(A) == len(B) == len(res[arm[0]]):
            al = [50.0 * (a['success'].mean() + b['success'].mean()) for (_, a), (_, b) in zip(A, B)]; two = [rate(r, lambda x: x['success']) for _, r in res[arm[0]]]
            pk = [50.0 * (a['pickup'].mean() + b['pickup'].mean()) for (_, a), (_, b) in zip(A, B)]
            print('  %-30s %-21s alone %s   picked up alone %s   with two %s' % (arm[1], arm[3], ms(al), ms(pk), ms(two)))


def table_reach(res):
    print('\nTwo blocks: where the jaws go (the pads within 6 cm of a block, %): the meant block | another block | neither | nearer the meant block than any other;  of the trials with no pick: the meant | another | neither')
    for arm in ARMS:
        if arm[0] not in res or arm[3] != 'two blocks':
            continue
        R = res[arm[0]]; f = lambda r, g: 100.0 * np.mean([g(x) for x in r]) if r else float('nan')      # noqa: E731
        m = lambda x: x['reach'] < 0.06; o = lambda x: x['reach_other'] < 0.06      # noqa: E731
        N = [[x for x in r if x['pick'] == 'none'] for _, r in R]
        print('  %-30s %s | %s | %s | %s;  %s | %s | %s' % (arm[1], ms([f(r, m) for _, r in R]), ms([f(r, o) for _, r in R]), ms([f(r, lambda x: not m(x) and not o(x)) for _, r in R]),
              ms([f(r, lambda x: x['reach'] < x['reach_other']) for _, r in R]), ms([f(r, m) for r in N], '%4.1f'), ms([f(r, o) for r in N], '%4.1f'), ms([f(r, lambda x: not m(x) and not o(x)) for r in N], '%4.1f')))


def table_told(res):
    """The same scene with block A meant and with block B meant: how much the telling changes what the model does."""
    print('\nTwo blocks, the same scene with each block meant in turn (told runs): the jaws at the end of the first plan (tick 99) apart between the two, cm, median of the scenes | scenes with them under 1 cm apart, % | scenes where the jaws come nearest the same block both times, %')
    for arm in ARMS:
        if arm[0] not in res or arm[3] != 'two blocks' or not arm[2]:
            continue
        med, close, same = [], [], []
        for _, r in res[arm[0]]:
            S = {}
            for x in r:
                S.setdefault(x['scene'], {})[x['meant']] = x
            P = [(v['a'], v['b']) for v in S.values() if len(v) == 2]
            if not P:
                continue
            dist = np.array([100 * np.linalg.norm(a['first'] - b['first']) for a, b in P])
            med.append(float(np.median(dist))); close.append(100 * float((dist < 1).mean()))
            same.append(100 * float(np.mean([(a['reach'] < a['reach_other']) != (b['reach'] < b['reach_other']) for a, b in P])))
        if med:
            print('  %-30s %s | %s | %s' % (arm[1], ms(med), ms(close), ms(same)))


def table_grid(d, stem='grid'):
    tc, dens = trained_cells(); out = {}
    print('\nOne block on the 5 x 5 grid (%s): %% of trials. Trained region: the %d cells with at least five training places within 40 mm' % (stem, int(tc.sum())))
    print('  %-30s %-21s | %-26s | %-26s | %-26s || trained region: %-24s | %-24s | outside: pickup' % ('model', 'trained on', 'pickup', 'approach', 'in the bowl', 'pickup', 'approach'))
    for arm in ARMS:
        R = runs(d, arm, stem, one)
        if not R:
            continue
        inr = [tc[r['cell']] for _, r in R]
        print('  %-30s %-21s | %-26s | %-26s | %-26s || %-40s | %-24s | %s' % (
            arm[1], arm[3], ms([100 * r['pickup'].mean() for _, r in R]), ms([100 * r['approach'].mean() for _, r in R]), ms([100 * r['success'].mean() for _, r in R]),
            ms([100 * r['pickup'][m].mean() for (_, r), m in zip(R, inr)]), ms([100 * r['approach'][m].mean() for (_, r), m in zip(R, inr)]), ms([100 * r['pickup'][~m].mean() for (_, r), m in zip(R, inr)])))
        out[arm[0]] = R
    return out, tc, dens


def cell_map(R, key):
    """mean over runs of the per-cell rate, 5 x 5 (x index, y index), NaN where no trials"""
    m = np.full((len(R), 25), np.nan)
    for i, (_, r) in enumerate(R):
        for c in np.unique(r['cell']):
            m[i, c] = 100.0 * r[key][r['cell'] == c].mean()
    have = np.isfinite(m).any(0); out = np.full(25, np.nan); out[have] = np.nanmean(m[:, have], 0)      # a cell without trials stays NaN, without numpy's warning
    return out.reshape(5, 5)


ERR_BINS = ((0, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.04), (0.04, 0.06), (0.06, 0.10), (0.10, 0.20), (0.20, 9))


def noise_trials(d, arm):
    """The trials of the noise probe with how far off the place told really was, all sigma pooled: arrays err (m, told
    place to the meant block), oth (m, told place to the other block), pick, suc; None without results. The evaluator
    draws the error from a generator of its own (sim_policy_eval.py: default_rng(20261211), two numbers per trial in
    order), so the same draws are made again here."""
    T = []
    for tag in arm[4]:
        for n in (1, 2, 5, 10, 20):
            rows = read(d / ('%s_noise%d.csv' % (tag, n))); tr = many(d, tag, 'noise%d' % n)
            if rows is None or tr is None:
                continue
            e = np.random.default_rng(20261211).normal(0.0, n / 100, (len(rows), 2)); at = {(int(r['scene']), r['told']): i for i, r in enumerate(rows)}
            for x in tr:
                r = x['row']; m = x['meant']; o = 'b' if m == 'a' else 'a'; ei = e[at[(x['scene'], m)]]
                told = np.array([float(r[m + 'x']), float(r[m + 'y'])]) + ei
                T.append((float(np.hypot(*ei)), float(np.hypot(told[0] - float(r[o + 'x']), told[1] - float(r[o + 'y']))), x['pick'], x['success']))
    if not T:
        return None
    return dict(err=np.array([t[0] for t in T]), oth=np.array([t[1] for t in T]), pick=np.array([t[2] for t in T]), suc=np.array([t[3] for t in T]))


def noise_by_error(d, arm):
    N = noise_trials(d, arm)
    if N is None:
        return
    err, oth, pick, suc = N['err'], N['oth'], N['pick'], N['suc']
    line = lambda m: '%5.1f | %5.1f | %5.1f | %5.1f   (n %d)' % (*[100 * (pick[m] == k).mean() for k in PICK], 100 * suc[m].mean(), m.sum())      # noqa: E731
    print('\nThe same trials by how far the place told lay from the meant block (sigma 1 to 20 cm pooled, %d trials): correct | wrong | no pick | task success, %%' % len(err))
    for lo, hi in ERR_BINS:
        m = (err >= lo) & (err < hi)
        if m.sum():
            print('  %-30s %s' % ('%d to %d mm' % (1000 * lo, 1000 * hi) if hi < 9 else 'over %d mm' % (1000 * lo), line(m)))
    print('  by where the place told lay: correct | wrong | no pick | task success, %')
    for lab, m in (('nearer the meant block', err <= oth), ('nearer the other block', oth < err), ('within 20 mm of the other', oth < 0.02), ('20 to 40 mm from the other', (oth >= 0.02) & (oth < 0.04))):
        if m.sum():
            print('  %-30s %s' % (lab, line(m)))


def table_probes(d, res):
    arm = {a[0]: a for a in ARMS}
    line = lambda R: ' | '.join(ms([rate(r, lambda x, k=k: x['pick'] == k) for _, r in R], '%4.1f') for k in PICK) + ' | ' + ms([rate(r, lambda x: x['success']) for _, r in R], '%4.1f')      # noqa: E731
    print('\nProbes of the two-block vACT+ (T18): correct pick | wrong pick | no pick | task success, %')
    for lab, stem in [('as trained', 'two100')] + [('place told off by sigma %d cm' % n, 'noise%d' % n) for n in (1, 2, 5, 10, 20)] + [('the meant block red', 'redtold'), ('the other block red', 'redother')] + [
            ('blocks %d cm apart' % c, 'prox%d' % c) for c in (4, 6, 8, 10, 12, 15)]:
        R = runs(d, arm['T18'], stem, many)
        if R:
            print('  %-30s %s' % (lab, line(R)))
    noise_by_error(d, arm['T18'])
    print('\nThree identical blocks (never seen in training), each meant in turn: correct | wrong | no pick | task success, %; then correct pick by where the meant block lies (largest y / between / smallest y)')
    from act_io import prompt_for
    for k in ('T18', 'T25', 'T26'):
        R = runs(d, arm[k], 'three', many)
        if R:
            role = lambda x: prompt_for((float(x['row'][x['meant'] + 'x']), float(x['row'][x['meant'] + 'y'])), [(float(x['row'][o + 'x']), float(x['row'][o + 'y'])) for o in 'abc' if o != x['meant']]).split()[-1]      # noqa: E731
            print('  %-30s %s   || %s' % (arm[k][1], line(R), ' / '.join(ms([rate([x for x in r if role(x) == w], lambda x: x['pick'] == 'correct') for _, r in R], '%4.1f') for w in ('left', 'middle', 'right'))))
    role = lambda x: prompt_for((float(x['row'][x['meant'] + 'x']), float(x['row'][x['meant'] + 'y'])), [(float(x['row'][o + 'x']), float(x['row'][o + 'y'])) for o in 'abc' if (o + 'x') in x['row'] and o != x['meant']]).split()[-1]      # noqa: E731
    cw = lambda R, w: ' / '.join(ms([rate([x for x in r if role(x) == w], lambda x, k=k: x['pick'] == k) for _, r in R], '%4.1f') for k in ('correct', 'wrong'))      # noqa: E731
    print('\nThe instruction in other words (T25): correct | wrong | no pick | task success, %;  then by the block meant, correct / wrong: the left one (larger y) || the right one')
    for lab, stem in (('"on the left / right"', 'two100'), ('"on the left / right side"', 'side'), ('"the leftmost / rightmost block"', 'most')):
        R = runs(d, arm['T25'], stem, many)
        if R:
            print('  %-34s %s;  %s || %s' % (lab, line(R), cw(R, 'left'), cw(R, 'right')))
    for k in ('T18', 'T25', 'T26'):
        R = runs(d, arm[k], 'three', many)
        if R:
            print('\nThree blocks, %s, by the block meant (correct / wrong pick %%; in the bowl %%): %s' % (arm[k][1], '   '.join('%s: %s; %s' % (
                {'left': 'largest y', 'middle': 'between', 'right': 'smallest y'}[w] + ({'left': ' ("on the left")', 'middle': ' ("in the middle", never trained)', 'right': ' ("on the right")'}[w] if k == 'T25' else ''), cw(R, w),
                ms([rate([x for x in r if role(x) == w], lambda x: x['success']) for _, r in R], '%4.1f')) for w in ('left', 'middle', 'right'))))
            took = {}
            for _, r in R:
                for x in r:
                    if x['pick'] == 'wrong':
                        q = 'two at once' if len(x['picked']) != 1 else role(dict(row=x['row'], meant=x['picked'])); took[(role(x), q)] = took.get((role(x), q), 0) + 1
            print('  wrong picks, meant -> taken, all runs: %s' % (', '.join('%s -> %s %d' % (a, b, n) for (a, b), n in sorted(took.items())) or 'none'))
    print('\nBy how far apart in y the two blocks lie (left and right are told by y): correct / wrong pick %, all runs')
    for k in ('T18', 'T25', 'T26'):
        if k in res:
            tr = [x for _, r in res[k] for x in r]; dy = np.array([abs(float(x['row']['ay']) - float(x['row']['by'])) for x in tr])
            print('  %-30s %s' % (arm[k][1], '   '.join('%d to %d mm: %.0f / %.0f (n %d)' % (1000 * lo, 1000 * hi, rate([x for x, m in zip(tr, (dy >= lo) & (dy < hi)) if m], lambda x: x['pick'] == 'correct'),
                                                    rate([x for x, m in zip(tr, (dy >= lo) & (dy < hi)) if m], lambda x: x['pick'] == 'wrong'), ((dy >= lo) & (dy < hi)).sum()) for lo, hi in ((0, 0.03), (0.03, 0.08), (0.08, 0.30)))))
    tc, _ = trained_cells()
    print('\nThe place told, off or coarse, with one block on the grid (10 a cell): pickup %, whole grid / trained region')
    for k in ('T18', 'T21', 'T22'):
        for lab, stem in [('as trained', 'grid10')] + [('off by sigma %d cm' % n, 'gridnoise%d' % n) for n in (2, 4)] + [('snapped to %d cm' % n, 'gridsnap%d' % n) for n in (1, 2, 4, 8)]:
            R = runs(d, arm[k], stem, one)
            if R:
                print('  %-30s %-22s %s / %s' % (arm[k][1], lab, ms([100 * r['pickup'].mean() for _, r in R], '%4.1f'), ms([100 * r['pickup'][tc[r['cell']]].mean() for _, r in R], '%4.1f')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(REPO / 'outputs' / 'two_block')); ap.add_argument('--plots', default=''); ap.add_argument('--only', default='')
    ap.add_argument('--keep-all', action='store_true', help='also count the trials in which a block did not lie where it was put when the trial began')
    a = ap.parse_args(); d = Path(a.dir); res = grid = None
    global KEEP_ALL
    KEEP_ALL = a.keep_all
    if a.only in ('', 'two'):
        res = table_two(d); detail_two(res); table_alone(d, res); table_reach(res); table_told(res)
    if a.only in ('', 'grid'):
        grid = table_grid(d)
    if a.only in ('', 'probes'):
        table_probes(d, res if res is not None else {})
    if KEEP_ALL:
        print('\nEvery trial counted (--keep-all), also those in which a block did not lie where it was put when the trial began.')
    else:
        print('\nLeft out: trials in which a block did not lie where it was put when the trial began (put against the resting arm). Per set, the same for every run unless noted:')
        by = {}
        for (tag, stem), v in sorted(LEFT.items()):
            by.setdefault(stem, {}).setdefault((v[0], v[1], tuple(v[2])), []).append(tag)
        for stem, vs in by.items():
            for (n, tot, which), tags in vs.items():
                print('  %-12s %3d of %d trials%s%s' % (stem, n, tot, (' (scenes or trials %s)' % ', '.join(map(str, which[:12])) + (' ...' if len(which) > 12 else '')) if n else '', '' if len(vs) == 1 else '   [%s]' % ', '.join(tags)))
    if a.plots:
        import paper_sim_plots
        paper_sim_plots.draw(d, Path(a.plots), res, grid)


if __name__ == '__main__':
    main()
