"""From one picture: what is the policy's first plan? Real first frame against the sim's rendering of the
same moment. No physics, no robot.

    python tools/analysis/first_chunk_aim.py <checkpoint> <repo_id> --starts demo_exact.csv
        [--look bench] [--npz out.npz] [--plot out.png --title "..." --subtitle "..."]
    python tools/analysis/first_chunk_aim.py --replot out.npz [--plot out.png --name T8 ...]      (report and figure again)
    python tools/analysis/first_chunk_aim.py <checkpoint> <repo_id> --starts demo_exact.csv --state-swap 60

A policy with n_action_steps = chunk size plans its first 100 actions (3.3 s) from the first observation
alone and looks again only then. For each episode of <repo_id> that plan is computed three times:
  real        the episode's own first frame: joint state, overhead and wrist pictures as recorded
  sim         the sim rendered at the same joint state, block where --starts has it (the CSV of
              sim_policy_eval.py --starts <repo_id> --csv, one row per episode in order), same state vector
  sim at rest as sim, with the arm and the state at the evaluator's rest pose (sim_policy_eval.HOMES)
  sim, dark   as sim, with the look bench_dark (the wrist picture toned to the real frames)
  mixed       the real overhead picture with the sim's wrist picture (bench, bench_dark), and the sim's
              overhead picture with the real wrist picture: which camera's rendering makes the difference
and set beside the operator's own first 100 commands. Per tick: the commanded gripper opening, and where
the model's jaw pads are with the arm at the commanded joints: distance of their midpoint from the block's
centre along the mat, height over the mat. Commands, not readings: the arm follows a degree or two behind
and some mm lower (policy_grasp_attempts.py), the same for every variant. Summaries: the tick the arm
is told to move off (0.1 rad from its first command), the tick the gripper is told to close (down to 0.35
after having been above 0.4; none if it stays open) and where the jaws are then, and where they are at the
end of the plan.
--state-swap T: real frames only. Does the policy take the arm's pose from the pictures or from the joint
state? Plans from the pictures and state of tick T, from the pictures of tick T with the state of tick 0,
and from the pictures of tick 0 with the state of tick T: where the first command has the arm.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'tools' / 'training')); sys.path.insert(0, str(REPO / 'tools' / 'analysis'))
from sim_replay import Sim, CAMERAS  # noqa: E402
from sim_look import Look  # noqa: E402
from sim_policy_eval import HOMES  # noqa: E402
from policy_grasp_attempts import Jaws, fold, OPEN, MEET  # noqa: E402

NAMES = ['the operator\'s own commands', 'plan from the real first frame', 'plan from the sim\'s picture of it', 'plan from the sim at the rest pose', 'sim, look bench_dark',
         'real overhead + sim wrist', 'sim overhead + real wrist', 'real overhead + sim wrist (dark)']


def close_tick(g):
    """first tick at which the commanded gripper g comes down to MEET after having been above OPEN (-1: never)"""
    armed = False
    for t, v in enumerate(g):
        if v > OPEN:
            armed = True
        elif armed and v < MEET:
            return t
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint', nargs='?'); ap.add_argument('repo', nargs='?'); ap.add_argument('--starts', default=''); ap.add_argument('--look', default='bench')
    ap.add_argument('--replot', default=''); ap.add_argument('--name', default='T7', help="the policy's name in the figure"); ap.add_argument('--state-swap', type=int, default=0)
    ap.add_argument('--npz', default=''); ap.add_argument('--plot', default=''); ap.add_argument('--title', default=''); ap.add_argument('--subtitle', default='')
    ap.add_argument('--held-out', default='9,19,29,39', help='episodes the checkpoint was not trained on')
    a = ap.parse_args()
    if a.replot:
        d = np.load(a.replot); report(d['commands'], d['jaws'], d['starts'], d['held_out'])
        if a.plot:
            plot(d['commands'], d['jaws'], a.plot, a.title, a.subtitle.replace('\\n', '\n'), a.name)
        return
    from act_io import COORD_KEY, coord_obs, load_act, load_metadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, pre, post = load_act(a.checkpoint, dev); N = policy.config.n_action_steps
    ds = LeRobotDataset(a.repo); ep = np.array(ds.hf_dataset['episode_index'])
    act = np.array(ds.hf_dataset['action'], np.float64); st = np.array(ds.hf_dataset['observation.state'], np.float64)
    starts = [(float(r['x0']), float(r['y0']), math.radians(float(r['yaw_deg']))) for r in csv.DictReader(open(a.starts))]
    look = Look(a.look); sim = Sim(); look.apply_model(sim.model); jaws = Jaws(); rest = np.array(HOMES['rest'])
    dark = Look('bench_dark'); simd = Sim(); dark.apply_model(simd.model)
    held = {int(v) for v in a.held_out.split(',') if v}
    meta = load_metadata(a.checkpoint); told = [None]      # the coordinate token: the block's place of the episode in hand

    def plan(state, images):
        obs = {'observation.state': torch.tensor(state, dtype=torch.float32).unsqueeze(0), 'task': ['']}
        for c in CAMERAS:
            obs['observation.images.' + c] = images[c]
        if told[0] is not None:
            obs[COORD_KEY] = told[0]
        policy.reset(); out = []
        with torch.no_grad():
            for _ in range(N):
                out.append(post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy().astype(np.float64))
        return np.array(out)

    def rendered(state, xy, yaw, lk=None, sm=None):
        lk, sm = lk or look, sm or sim
        sm.reset(state, xy, yaw)
        return {c: torch.from_numpy(lk.render(sm, c)).permute(2, 0, 1).float().div(255.0).unsqueeze(0) for c in CAMERAS}

    eps = [int(e) for e in np.unique(ep)][:len(starts)]
    if a.state_swap:
        T = a.state_swap; rows = []
        for i, e in enumerate(eps):
            idx = np.where(ep == e)[0]; x, y, w = starts[i]; told[0] = coord_obs(meta, x, y)
            pics = {t: {c: ds[int(idx[t])]['observation.images.' + c].unsqueeze(0) for c in CAMERAS} for t in (0, T)}
            sets = [('pictures and state of tick 0', 0, 0), ('pictures and state of tick %d' % T, T, T), ('pictures of tick %d, state of tick 0' % T, T, 0), ('pictures of tick 0, state of tick %d' % T, 0, T)]
            r = []
            for _, tp, ts_ in sets:
                c = plan(st[idx[ts_]], pics[tp]); z0 = jaws.at(c[0], (x, y), w)[0]
                move = np.where(np.abs(c[:, :5] - c[0, :5]).max(1) > 0.1)[0]
                r += [1000 * z0, c[0, 5], np.degrees(np.abs(c[0, :5] - st[idx[tp], :5]).max()), np.degrees(np.abs(c[0, :5] - st[idx[ts_], :5]).max()), close_tick(c[:, 5])]
            rows.append(r + [1000 * jaws.at(st[idx[0]], (x, y), w)[0], 1000 * jaws.at(st[idx[T]], (x, y), w)[0]])
            print('ep %2d done' % e, flush=True)
        R = np.array(rows, float)
        print('\nthe arm as read: jaws %.0f mm high at tick 0, %.0f mm at tick %d (medians)' % (np.median(R[:, -2]), np.median(R[:, -1]), T))
        print('%-40s first command: jaws high (mm)  gripper   from the pose in the pictures (deg, worst joint)   from the pose in the state   closes within the plan' % 'given to the policy')
        for k, (name, _, _) in enumerate(sets):
            x = R[:, 5 * k:5 * k + 5]
            print('%-40s %10.0f (%3.0f to %3.0f)   %+6.2f   %10.1f (%4.1f to %4.1f)   %26.1f (%4.1f to %4.1f)   %d of %d' % (name, np.median(x[:, 0]), np.percentile(x[:, 0], 10), np.percentile(x[:, 0], 90), np.median(x[:, 1]),
                  np.median(x[:, 2]), np.percentile(x[:, 2], 10), np.percentile(x[:, 2], 90), np.median(x[:, 3]), np.percentile(x[:, 3], 10), np.percentile(x[:, 3], 90), (x[:, 4] >= 0).sum(), len(x)))
        return
    K = len(NAMES); C = np.zeros((len(eps), K, N, 6)); G = np.zeros((len(eps), K, N, 3))      # commands; distance from the block (m), height (m), jaw line (deg)
    for i, e in enumerate(eps):
        idx = np.where(ep == e)[0]; x, y, w = starts[i]; f0 = ds[int(idx[0])]; s0 = st[idx[0]]; told[0] = coord_obs(meta, x, y)
        real = {c: f0['observation.images.' + c].unsqueeze(0) for c in CAMERAS}
        rs, rd = rendered(s0, (x, y), w), rendered(s0, (x, y), w, dark, simd); o, wr = CAMERAS
        C[i] = [act[idx][:N], plan(s0, real), plan(s0, rs), plan(rest, rendered(rest, (x, y), w)), plan(s0, rd),
                plan(s0, {o: real[o], wr: rs[wr]}), plan(s0, {o: rs[o], wr: real[wr]}), plan(s0, {o: real[o], wr: rd[wr]})]
        for k in range(K):
            for t in range(N):
                z, _, _, ang, mx, my = jaws.at(C[i, k, t], (x, y), w); G[i, k, t] = [math.hypot(mx, my), z, ang]
        print('ep %2d done' % e, flush=True)
    S = np.array(starts[:len(eps)]); heldm = np.array([e in held for e in eps])
    if a.npz:
        np.savez_compressed(a.npz, episodes=np.array(eps), held_out=heldm, starts=S, commands=C, jaws=G, names=np.array(NAMES))
    report(C, G, S, heldm)
    if a.plot:
        plot(C, G, a.plot, a.title, a.subtitle.replace('\\n', '\n'), a.name)


def report(C, G, S, heldm):
    n, K, N, _ = C.shape
    move = np.array([[(np.where(np.abs(C[i, k, :, :5] - C[i, k, 0, :5]).max(1) > 0.1)[0][:1].tolist() or [-1])[0] for k in range(K)] for i in range(n)])
    close = np.array([[close_tick(C[i, k, :, 5]) for k in range(K)] for i in range(n)])

    def line(label, m):
        for k, name in enumerate(NAMES):
            mv, cl = move[m, k], close[m, k]; ok = cl >= 0; idx = np.where(m)[0]
            at = np.array([G[i, k, close[i, k]] for i in idx if close[i, k] >= 0]); end = G[idx, k, N - 1]
            s = '%-22s %-36s first command: jaws %5.1f mm high, gripper %+.2f | moves off at tick %3.0f | closes the jaws in %2d of %2d' % (
                label if k == 0 else '', name, 1000 * np.median(G[idx, k, 0, 1]), np.median(C[idx, k, 0, 5]), np.median(mv[mv >= 0]) if (mv >= 0).any() else -1, ok.sum(), m.sum())
            if ok.any():
                s += ', at tick %3.0f, jaws %5.1f mm from the block (%4.1f to %5.1f; within 15 mm: %2d), %4.1f mm high, jaw line %2.0f deg (over 30: %d)' % (
                    np.median(cl[ok]), 1000 * np.median(at[:, 0]), 1000 * np.percentile(at[:, 0], 10), 1000 * np.percentile(at[:, 0], 90), (at[:, 0] < 0.015).sum(), 1000 * np.median(at[:, 1]), np.median(at[:, 2]), (at[:, 2] > 30).sum())
            if (~ok).any():
                e = end[~ok]
                s += ' | open at tick %d in %2d: jaws %5.1f mm from the block (%4.1f to %5.1f), %4.1f mm high' % (N - 1, (~ok).sum(), 1000 * np.median(e[:, 0]), 1000 * np.percentile(e[:, 0], 10), 1000 * np.percentile(e[:, 0], 90), 1000 * np.median(e[:, 1]))
            print(s)
    print('\nmedians (10th to 90th percentile)')
    line('all episodes', np.ones(n, bool)); line('trained on', ~heldm); line('not trained on', heldm)
    f = fold(np.degrees(S[:, 2]))
    for lo, hi in ((0, 20), (20, 45), (45, 70), (70, 90.01)):
        line('heading %d to %d deg' % (lo, min(hi, 90)), (f >= lo) & (f < hi))


def plot(C, G, out, title, subtitle, name='T7'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
    SETS = [(0, '#8a8a8a', 'the operator\'s own commands'), (1, '#257de0', '%s\'s plan from the real first frame' % name), (2, '#f47230', '%s\'s plan from the sim\'s picture of that frame' % name)]
    n, _, N, _ = C.shape; t = np.arange(N) / 30.0
    rows = [('gripper command (rad)', lambda k: C[:, k, :, 5], (-0.3, 1.5), ''), ('jaws to the block\'s centre (mm)', lambda k: 1000 * G[:, k, :, 0], (0, 330), ''),
            ('jaws\' height over the mat (mm)', lambda k: 1000 * G[:, k, :, 1], (0, 200), '')]
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.2, 9.4), dpi=120, sharex=True, sharey='row')
    for r, (ylabel, get, ylim, _) in enumerate(rows):
        for c, (k, col, name) in enumerate(SETS):
            ax = axes[r, c]; Y = get(k)
            ax.plot(t, Y.T, color=col, lw=0.7, alpha=0.35, zorder=3)
            ax.plot(t, np.median(Y, 0), color=col, lw=2.2, zorder=4)
            if r == 0:
                ax.axhline(MEET, color='#c2c2c2', lw=0.8, ls=(0, (3, 3)), zorder=2)
                closes = sum(close_tick(C[i, k, :, 5]) >= 0 for i in range(n))
                ax.set_title('%s\njaws told to close within the plan in %d of %d' % (name[0].upper() + name[1:], closes, n), loc='left', fontsize=9.5, color=INK, pad=6, linespacing=1.4)
                if c == 0:
                    ax.text(0.04, MEET + 0.04, 'below this line the jaws are\ntold to block width or less', fontsize=8, color=INK2, va='bottom', linespacing=1.3)
            if r == 1:
                ax.axhspan(0, 15, color='#f1f1f1', zorder=1)
                if c == 2:
                    ax.text(0.04, 300, 'grey band: within 15 mm', fontsize=8, color=INK2, va='top')
            ax.set_ylim(*ylim); ax.set_xlim(0, N / 30.0)
            ax.tick_params(colors=INK2, labelsize=8, length=0); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
            for sname, sp in ax.spines.items():
                sp.set_visible(sname in ('left', 'bottom')); sp.set_color('#c2c2c2')
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)
            if r == len(rows) - 1:
                ax.set_xlabel('time from the first frame (s)', fontsize=8.5, color=INK2)
    fig.text(0.008, 0.008, 'Thin lines: the 49 episodes. Thick line: their median at each tick. Jaw positions: the midpoint of the model\'s jaw pads with the arm at the commanded joints.', ha='left', fontsize=8, color=INK2)
    h = fig.get_figheight(); fig.text(0.008, 1 - 0.12 / h, title, ha='left', va='top', fontsize=13, color=INK)
    if subtitle:
        fig.text(0.008, 1 - 0.40 / h, subtitle, ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.35)
    fig.tight_layout(rect=(0, 0.02, 1, 1 - (0.5 + 0.2 * (subtitle.count('\n') + 1 if subtitle else 0)) / h)); fig.savefig(out, facecolor='white'); print('wrote', out)


if __name__ == '__main__':
    main()
