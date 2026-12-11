"""Closed-loop evaluation of a checkpoint in the MuJoCo scene, offline (no ROS, faster than real time).

    <python with mujoco + lerobot + torch> tools/sim_policy_eval.py <checkpoint> [--trials 20] [--look "<spec>"]
        [--home rest|expert|q1,..,q6] [--steps 450] [--max-velocity 0] [--max-lag 0] [--starts <repo_id>] [--at "x,y,yaw_deg;..."] [--jitter mm,deg] [--heading deg] [--csv out.csv] [--traj out.npz] [--sheet out.png]
        [--n-action-steps 25 | --ensemble 0.01] [--coord-shift dx_mm,dy_mm]
        [--second area|"x,y,yaw_deg;..." [--second-seed 1] [--min-sep 0.09] [--told both|a|b|c] [--alone a|b] [--third area|"x,y,yaw_deg;..."]]
        [--grid "x0,x1,nx;y0,y1,ny" --per-cell 20 --cell-radius 0.02] [--coord-noise cm] [--coord-snap cm] [--recolour told|other=r,g,b]

Mirrors so100_lerobot/policy_node.py (30-tick ramp from the current pose, 0.05 rad per tick limit, the
checkpoint's own chunking) and scores like tools/policy_eval_sim.py (block centre inside the bowl rim,
z < 0.06 m). --max-velocity/--max-lag add the real driver's setpoint limits (dual_arm.launch.py). The
block starts at random in the expert's reset area, or with --starts where the overhead detector sees it
in the first frame of that dataset's episodes, or with --at at the places given; --jitter moves each
start by up to that many mm in x and y and degrees in heading (uniform, --seed); --heading lays every
block at that heading (0: long side along x), keeping the places. --csv: one row per trial. --traj: every
trial tick by tick (joints as read, command sent, block, midpoint of the jaw pads), for
tools/analysis/policy_grasp_attempts.py. --look: bench, bench_dark, scene or a spec (so100_sim/look.py);
several may be given. Unlike the sim node this tool defaults to the plain scene and no driver limits: for
the sim node's defaults pass --look bench --max-velocity 1.5 --max-lag 0.2.
--n-action-steps: actions carried out per look (default: the checkpoint's, for T7 the whole chunk of 100);
--picture-delay N: the policy is given the pictures of N ticks ago with the current joint state.
--ensemble: look at every tick and average the overlapping plans with this coefficient (ACT's temporal
ensembling, 0.01 in the paper).
A checkpoint trained with --language is given the instruction for the block that is meant (act_io.prompt_for: left or
right of the other block, "pick the block" for one alone); one trained with --marker gets the disc drawn at that
block's start in the overhead picture. Both count as told, like the coordinate.
A checkpoint trained with the coordinate token (train_act.py --coord) is given the block's start, as the
simulator has it; --coord-shift moves the place it is told by that many mm in x and y, the block staying
where it is: does the policy go by the coordinate or by the pictures?
--second: two identical blocks (sim_replay.Sim(blocks=2)). Block A lies at the start the options above give, block B at
the places given, or with "area" at random in --area (--second-seed), at least --min-sep m from A (centre to centre).
A checkpoint with the coordinate token runs every scene twice, told A's place and told B's (--told); the scene itself
is the same both times, block for block. A checkpoint without the token runs it once (told "-"): nothing it is given
says which block is meant. A block is delivered once it has lain in the bowl, out of the jaws, for 15 ticks running,
and the trial ends there: a policy that has delivered goes on to the other block or starts over (E35). The CSV gives
per trial which block was touched first, lifted first and delivered, and where both ended; --traj carries block B in
columns 19 to 22 (x, y, z, yaw), block A where the one block was, and NaN after the trial's end.
--third: a third identical block C as well (the paper's zero-shot three-block test), placed like B (with "area": drawn
after all the B's, from the same generator, at least --min-sep from A and from B); told runs then go a, b, c.
--pair "cx,cy,sep_cm[,jitter_mm]": the paper's proximity test. Blocks A and B lie sep_cm apart, centre to centre, on
either side of the point (itself moved up to jitter_mm, default 8, in x and y), in a random direction and at random
headings, drawn again while they touch each other or anything else.
--paraphrase side|most: a --language checkpoint is told "on the left side" / "the leftmost block".
--alone a|b: the control of a two-block set: the same places with only block A, or only block B, on the mat, run and
scored as any one-block set (the places are the very numbers of the two-block run, not read back from its CSV).
--grid: one block at the cells of a grid (the paper's held-out 5 x 5 grid): --per-cell trials at each, the block up to
--cell-radius m from the cell's centre at a random heading (--seed), x outermost. A cell where over a quarter of 200
draws put the block against the resting arm or the bowl gets no trials (it is named in the RESULT line); elsewhere such
a draw is drawn again. The cell of a trial is the centre nearest its start.
--coord-noise: the place told is off by a Gaussian draw of that many cm in x and in y, one draw per trial from a
generator of its own (the same draws for every checkpoint). --coord-snap: the place told is rounded to a grid of that
many cm. --recolour: with two blocks, the block that is meant (told) or the other one gets this colour (r,g,b in 0..1).
--friction "mat,pads": multiply the scene's sliding friction of the block on the mat (0.5) and of the block in
the jaws (2) by these factors, to see how much a result hangs on values that were never measured on the bench.
--droop, --jaw-offset, --jaw-give emulate three measured differences of the real arm that the scene does
not model (docs/experiments.md E17; sim_replay.Sim).
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools')); sys.path.insert(0, str(REPO / 'tools' / 'training'))
from sim_replay import Sim, CAMERAS, FPS, BOWL, BOWL_R, to_bgr  # noqa: E402
from sim_look import Look  # noqa: E402

HOMES = {'rest': [0.0, -1.6, 1.58, 1.2, 1.6, -0.17], 'expert': [0.0, -1.6, 0.2, 1.25, 0.0, 0.5]}


# Other words for the instructions a --language checkpoint was trained on (the paper's paraphrase test)
PARAPHRASE = {'': {}, 'side': {'pick the block on the left': 'pick the block on the left side', 'pick the block on the right': 'pick the block on the right side'},
              'most': {'pick the block on the left': 'pick the leftmost block', 'pick the block on the right': 'pick the rightmost block'}}


class TwoBlocks:
    """Which of the blocks (two, or three) a trial touches (moved 5 mm, or lifted), lifts (centre above 0.03 m) and delivers."""

    def __init__(self, sim):
        self.sim = sim; self.ids = tuple(sim.duplos); n = len(self.ids); self.p0 = self.pos(); self.maxz = [0.0] * n
        self.touch = [-1] * n; self.lift = [-1] * n; self.run = [0] * n; self.deliver_tick = -1

    def pos(self):
        return [self.sim.block_at(k) for k in range(len(self.ids))]

    def in_bowl(self):
        return [bool(np.linalg.norm(p[:2] - BOWL) < BOWL_R and p[2] < 0.06) for p in self.pos()]

    def tick(self, step):
        """After every sim step. True once a block has lain in the bowl, out of both jaws, for 15 ticks running."""
        for k, (p, inb) in enumerate(zip(self.pos(), self.in_bowl())):
            self.maxz[k] = max(self.maxz[k], p[2])
            if self.lift[k] < 0 and p[2] > 0.03:
                self.lift[k] = step
            if self.touch[k] < 0 and (np.linalg.norm(p[:2] - self.p0[k][:2]) > 0.005 or p[2] > 0.03):
                self.touch[k] = step
            self.run[k] = self.run[k] + 1 if inb and self.sim.jaws_on(self.ids[k]) == 0 else 0
            if self.run[k] >= 15 and self.deliver_tick < 0:
                self.deliver_tick = step - 14
        return self.deliver_tick >= 0

    @staticmethod
    def first(ticks):
        """The block (a, b, c) with the earliest tick; several letters if they share it; '' if none has one."""
        t = [v for v in ticks if v >= 0]
        return ''.join('abc'[k] for k, v in enumerate(ticks) if v == min(t)) if t else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint'); ap.add_argument('--trials', type=int, default=20); ap.add_argument('--look', action='append')
    ap.add_argument('--home', default='rest'); ap.add_argument('--steps', type=int, default=450)
    ap.add_argument('--max-velocity', type=float, default=0.0); ap.add_argument('--max-lag', type=float, default=0.0)
    ap.add_argument('--starts', default=''); ap.add_argument('--area', default='0.17,0.30,-0.05,0.20'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jitter', default='', help='"mm,deg": move every start by up to this much (uniform)'); ap.add_argument('--csv', default='')
    ap.add_argument('--heading', default='', help='deg: lay every block at this heading, keeping the places')
    ap.add_argument('--n-action-steps', type=int, default=0, help="actions carried out per look (0: the checkpoint's)")
    ap.add_argument('--first-action-steps', type=int, default=0, help='actions carried out from the first plan (0: as --n-action-steps); as the policy node')
    ap.add_argument('--ensemble', type=float, default=0.0, help='look at every tick and average the overlapping plans with this coefficient (0: off)')
    ap.add_argument('--picture-delay', type=int, default=0, help='ticks by which the pictures given to the policy are old (the joint state stays current), as cameras and transport make them')
    ap.add_argument('--traj', default='', help='npz: per trial and tick, the joints as read (6), the command sent (6), the block (x, y, z, yaw) and the midpoint of the two jaw pads (x, y, z)')
    ap.add_argument('--at', default='', help='block starts given outright, "x,y,yaw_deg;x,y,yaw_deg;..." (e.g. where it lay in trials on the real arm)')
    ap.add_argument('--sheet', default='', help='contact sheet of the first trials (overhead and wrist every 1.5 s)')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--jaw-offset', type=float, default=0.0, help="rad the real jaws stand wider than the model's at the same reading (sim_replay.Sim), e.g. 0.06")
    ap.add_argument('--jaw-give', type=float, default=0.0, help='rad the real jaws open further under the grasp (sim_replay.Sim), e.g. 0.115')
    ap.add_argument('--coord-shift', default='', help='"dx_mm,dy_mm": the place given to a checkpoint with the coordinate token is this far from where the block lies')
    ap.add_argument('--friction', default='', help='"mat,pads": factors on the sliding friction of the block on the mat and of the block in the jaws')
    ap.add_argument('--second', default='', help='two blocks: where block B lies, "area" (at random in --area) or "x,y,yaw_deg;..." (one per start)')
    ap.add_argument('--second-seed', type=int, default=1); ap.add_argument('--min-sep', type=float, default=0.09, help='m, centre to centre, for --second area')
    ap.add_argument('--alone', default='', choices=['', 'a', 'b'], help='with --second: only block A, or only block B, at its place of the two-block set: a one-block run')
    ap.add_argument('--third', default='', help='three blocks: where block C lies, as --second')
    ap.add_argument('--told', default='both', choices=['both', 'a', 'b', 'c'], help='two blocks, checkpoint with the coordinate token: which block it is told the place of')
    ap.add_argument('--grid', default='', help='"x0,x1,nx;y0,y1,ny": one block at the cells of this grid'); ap.add_argument('--per-cell', type=int, default=20); ap.add_argument('--cell-radius', type=float, default=0.02)
    ap.add_argument('--coord-noise', type=float, default=0.0, help='cm: Gaussian error of the place told, per trial'); ap.add_argument('--coord-snap', type=float, default=0.0, help='cm: the place told is rounded to this grid')
    ap.add_argument('--recolour', default='', help='two blocks: "told=r,g,b" or "other=r,g,b"')
    ap.add_argument('--pair', default='', help='two blocks "cx,cy,sep_cm[,jitter_mm]": A and B that far apart, centre to centre, about this point (the paper\'s proximity test); --trials scenes')
    ap.add_argument('--paraphrase', default='', choices=['', 'side', 'most'], help='a checkpoint trained with --language: "on the left side" / "the leftmost block" in place of the instruction it was trained on')
    ap.add_argument('--prompt', default='', help='a checkpoint trained with --language: this instruction for every trial, in place of the one for the block that is meant (paraphrases)')
    ap.add_argument('--droop', default='', help='"<m per m>,<from reach m>": emulate the real arm standing lower than its joints read (sim_replay.Sim), e.g. 0.118,0.165')
    a = ap.parse_args()
    from act_io import COORD_KEY, MARKER, coord_obs, draw_marker, language_obs, load_act, load_metadata, prompt_for
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    overrides = {'n_action_steps': 1, 'temporal_ensemble_coeff': a.ensemble} if a.ensemble > 0 else ({'n_action_steps': a.n_action_steps} if a.n_action_steps > 0 else None)
    policy, pre, post = load_act(a.checkpoint, dev, overrides)
    look_every = int(policy.config.n_action_steps); meta = load_metadata(a.checkpoint)
    cams = [c for c in CAMERAS if c in (meta.get('cameras') or CAMERAS)]          # a checkpoint trained on one camera is given that one
    is_told = bool(meta.get('coord') or meta.get('language') or meta.get('marker')); marker_cam = None
    lazy = a.ensemble <= 0 and a.picture_delay <= 0 and hasattr(policy, '_action_queue')
    if meta.get('marker'):
        from so100_expert.perception import Camera
        marker_cam = Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml'))
    cshift = [float(v) / 1000 for v in a.coord_shift.split(',')] if a.coord_shift else [0.0, 0.0]
    if a.coord_shift and not meta.get('coord'):
        sys.exit('--coord-shift: this checkpoint takes no coordinate')
    looks = ('ensemble %.3g' % a.ensemble if a.ensemble > 0 else 'look every %d' % look_every) + (' (first plan %d)' % a.first_action_steps if a.first_action_steps else '') + (', pictures %d ticks old' % a.picture_delay if a.picture_delay else '') + (', friction x %s' % a.friction if a.friction else '') + (
        ", told the block's start" + (' shifted by %s mm' % a.coord_shift if a.coord_shift else '') if meta.get('coord') else ', told by instruction' + (' (paraphrase: %s)' % a.paraphrase if a.paraphrase else '') if meta.get('language') else ', told by marker' if meta.get('marker') else '') + ('' if len(cams) == len(CAMERAS) else ', cameras: %s' % ' '.join(cams)) + (
        ', place told off by sigma %.3g cm' % a.coord_noise if a.coord_noise else '') + (', place told snapped to %.3g cm' % a.coord_snap if a.coord_snap else '') + (', %s' % a.recolour if a.recolour else '')
    home = np.array(HOMES[a.home] if a.home in HOMES else [float(v) for v in a.home.split(',')])
    rng = np.random.default_rng(a.seed)
    if a.grid:
        (gx0, gx1, nx), (gy0, gy1, ny) = [[float(v) for v in t.split(',')] for t in a.grid.split(';')]; starts = []; chk = Sim(); skipped = []

        def draw(cx, cy):
            r, th = a.cell_radius * math.sqrt(rng.uniform()), rng.uniform(0, 2 * math.pi)
            c = (cx + r * math.cos(th), cy + r * math.sin(th), rng.uniform(-math.pi, math.pi)); chk.reset(home, c[:2], c[2])
            return c, chk.block_obstructed()
        for cx in np.linspace(gx0, gx1, int(nx)):
            for cy in np.linspace(gy0, gy1, int(ny)):
                if sum(draw(cx, cy)[1] for _ in range(200)) > 50:          # the resting arm or the bowl is there: no trials at this cell
                    skipped.append('%.3f,%.3f' % (cx, cy)); continue
                for _ in range(a.per_cell):
                    c, bad = draw(cx, cy)
                    while bad:
                        c, bad = draw(cx, cy)
                    starts.append(c)
        looks += ', grid %s, %d per cell within %.0f mm' % (a.grid, a.per_cell, 1000 * a.cell_radius) + (', no trials at %s (the block would lie against the resting arm or the bowl)' % ' and '.join(skipped) if skipped else '')
    elif a.pair:
        cx, cy, sep, jit = ([float(v) for v in a.pair.split(',')] + [8.0])[:4]; chk = Sim(blocks=2); starts = []; pair_second = []
        while len(starts) < a.trials:
            c = np.array([cx, cy]) + rng.uniform(-jit, jit, 2) / 1000; th = rng.uniform(0, 2 * math.pi); h = sep / 200 * np.array([math.cos(th), math.sin(th)])
            A, B = (*(c + h), rng.uniform(-math.pi, math.pi)), (*(c - h), rng.uniform(-math.pi, math.pi)); chk.reset(home, A[:2], A[2], B)
            if not chk.block_obstructed():          # two blocks a few cm apart fit only at some headings
                starts.append(A); pair_second.append(B)
        looks += ', the two blocks %.3g cm apart about %.3f, %.3f (within %.0f mm), in any direction' % (sep, cx, cy, jit)
    elif a.at:
        starts = [(float(x), float(y), math.radians(float(w))) for x, y, w in (t.split(',') for t in a.at.split(';') if t.strip())]
    elif a.starts:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from so100_expert.perception import Perception, Camera
        per = Perception(Camera(str(REPO / 'ros2_ws/src/so100_telemetry/config/overhead_cam_extrinsics.yaml')))
        ds = LeRobotDataset(a.starts); ep = np.array(ds.hf_dataset['episode_index']); starts = []
        for e in np.unique(ep)[:a.trials]:
            im = to_bgr(ds[int(np.where(ep == e)[0][0])]['observation.images.overhead_cam'])
            bowl = per.find_bowl(im); b = per.find_block(im, exclude_xy=bowl.xy if bowl else None, exclude_radius=0.13)
            if b is not None:
                starts.append((float(b.xy[0]), float(b.xy[1]), float(b.yaw)))
    else:
        x0, x1, y0, y1 = [float(v) for v in a.area.split(',')]
        starts = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi)) for _ in range(a.trials)]
    if a.heading:
        starts = [(x, y, math.radians(float(a.heading))) for x, y, _ in starts]
    if a.jitter:
        jm, jd = (float(v) for v in a.jitter.split(',')); jr = np.random.default_rng(a.seed + 1)
        starts = [(x + jr.uniform(-jm, jm) / 1000, y + jr.uniform(-jm, jm) / 1000, w + math.radians(jr.uniform(-jd, jd))) for x, y, w in starts]
    second = third = None; r2 = np.random.default_rng(a.second_seed)

    def others(spec, name, clear_of):
        """Where one more block lies in every scene: drawn in --area clear of the blocks already there, or given outright."""
        if spec == 'area':
            x0, x1, y0, y1 = [float(v) for v in a.area.split(',')]; out = []
            for n in range(len(starts)):
                while True:
                    c = (r2.uniform(x0, x1), r2.uniform(y0, y1), r2.uniform(-math.pi, math.pi))
                    if all(math.hypot(c[0] - p[n][0], c[1] - p[n][1]) >= a.min_sep for p in clear_of):
                        break
                out.append(c)
            return out
        out = [(float(x), float(y), math.radians(float(w))) for x, y, w in (t.split(',') for t in spec.split(';') if t.strip())]
        assert len(out) == len(starts), '%s: %d places for %d starts' % (name, len(out), len(starts))
        return out
    if a.pair:
        assert not a.second, '--pair places both blocks'; second = pair_second
    if a.second:
        second = others(a.second, '--second', [starts])
    if a.third:
        assert second, '--third goes with --second'
        third = others(a.third, '--third', [starts, second])
    if a.alone:
        assert second and not third, '--alone goes with --second'
        starts, second = (second if a.alone == 'b' else starts), None; looks += ', block %s of the two-block set alone' % a.alone.upper()
    nb = 1 + bool(second) + bool(third)
    if second is None:
        trials = [(n, st, None, '') for n, st in enumerate(starts)]
    else:
        tolds = (list('abc'[:nb]) if a.told == 'both' else [a.told]) if is_told else ['-']
        trials = [(n, st, [second[n]] + ([third[n]] if third else []), t) for n, st in enumerate(starts) for t in tolds]
        looks += ', %s blocks' % ('two', 'three')[nb - 2] + (' (B%s in the area, seed %d, at least %.0f mm apart)' % (' and C' if third else '', a.second_seed, 1000 * a.min_sep) if a.second == 'area' else '')
    for spec in (a.look or ['']):
        look = Look(spec); sim = Sim(droop=tuple(float(v) for v in a.droop.split(',')) if a.droop else None, jaw_offset=a.jaw_offset, jaw_give=a.jaw_give, blocks=nb); look.apply_model(sim.model)
        if a.friction:
            fm, fp = (float(v) for v in a.friction.split(',')); m = sim.model; floor = m.geom('floor').id
            blk = {g for g in range(m.ngeom) if m.geom(g).name in ('duplo_body', 'duplo2_body') or m.geom(g).name.startswith(('stud_', 'stud2_'))}
            for i in range(m.npair):          # block on the mat: the scene's explicit contact pairs
                if floor in (m.pair_geom1[i], m.pair_geom2[i]) and {int(m.pair_geom1[i]), int(m.pair_geom2[i])} & blk:
                    m.pair_friction[i, :2] *= fm
            for g in blk | {m.geom('fixed_pad').id, m.geom('moving_pad').id}:          # block in the jaws: the larger of the two geoms' values
                m.geom_friction[g, 0] *= fp
        ok_n = 0; lifted_n = 0; touched_n = 0; strips = []; rows = []; trajs = []; rows2 = []; noise = np.random.default_rng(20261211)
        if a.recolour:
            who, rgb = a.recolour.split('='); rgb = [float(v) for v in rgb.split(',')] + [1.0]; assert who in ('told', 'other') and second
            bg = [[g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == b] for b in sim.duplos]; mat0 = sim.model.geom_matid.copy(); rgba0 = sim.model.geom_rgba.copy()
        pads = [sim.model.geom(n).id for n in ('fixed_pad', 'moving_pad')]
        for n, (bx, by, byaw), b2, told in trials:          # b2: the other blocks of the scene, [B] or [B, C]; None with one block
            sim.reset(home, [bx, by], byaw, *(b2 or [])); two = TwoBlocks(sim) if b2 else None
            places = [(bx, by, byaw)] + (b2 or []); ti = 'abc'.index(told) if told in ('a', 'b', 'c') else 0
            if a.first_action_steps > 0 and a.ensemble <= 0:      # the queue is made at reset and must hold the longer of the two
                policy.config.n_action_steps = max(a.first_action_steps, look_every); policy.reset(); policy.config.n_action_steps = a.first_action_steps
            else:
                policy.reset()
            last_cmd = sim.q; ramp_from = sim.q; drv = sim.q; maxz = 0.0; b0 = sim.block; frames = []; tr = []; past = []
            tx, ty = places[ti][:2]          # the place the checkpoint is told: the block that is meant
            tx, ty = np.array([tx, ty]) + cshift + noise.normal(0.0, a.coord_noise / 100, 2) if a.coord_noise > 0 else (tx + cshift[0], ty + cshift[1])
            if a.coord_snap > 0:
                tx, ty = (round(v / (a.coord_snap / 100)) * (a.coord_snap / 100) for v in (tx, ty))
            coord = coord_obs(meta, tx, ty)
            if meta.get('language'):
                coord = language_obs(meta, a.prompt or PARAPHRASE[a.paraphrase].get(*[prompt_for(places[ti][:2], [q[:2] for k, q in enumerate(places) if k != ti])] * 2))
            mark = marker_cam.project(np.array([tx, ty, MARKER['z']])) if marker_cam else None
            if a.recolour:          # nothing told: block A is the one coloured as "told"
                sim.model.geom_matid[:] = mat0; sim.model.geom_rgba[:] = rgba0
                for g in [g for k in range(nb) if (k == ti) == (who == 'told') for g in bg[k]]:
                    sim.model.geom_matid[g] = -1; sim.model.geom_rgba[g] = rgb
            for step in range(a.steps):
                # A policy carrying out a plan does not read what it is given (lerobot's select_action takes the next action
                # of its queue): the pictures are rendered only at the ticks it looks, which is where nearly all the time goes
                if not lazy or len(policy._action_queue) == 0 or (a.sheet and n < 4 and step % 45 == 0):
                    im = {c: look.render(sim, c) for c in cams}
                    if mark is not None:
                        draw_marker(im[MARKER['camera']], mark)
                if a.picture_delay > 0:
                    past.append(im); im = past[0]; del past[:max(0, len(past) - a.picture_delay)]
                obs = {'observation.state': torch.tensor(sim.q, dtype=torch.float32).unsqueeze(0), 'task': ['']}
                for c in cams:
                    obs['observation.images.' + c] = torch.from_numpy(im[c]).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
                if coord is not None:
                    obs[COORD_KEY] = coord
                with torch.no_grad():
                    target = post(policy.select_action(pre(obs))).squeeze(0).float().cpu().numpy().astype(np.float64)
                if step == 0 and a.first_action_steps > 0 and a.ensemble <= 0: policy.config.n_action_steps = look_every
                cmd = ramp_from + (step + 1) / 30.0 * (target - ramp_from) if step < 30 else target
                cmd = last_cmd + np.clip(cmd - last_cmd, -0.05, 0.05); last_cmd = cmd
                if a.max_velocity > 0:
                    drv = drv + np.clip(cmd - drv, -a.max_velocity / FPS, a.max_velocity / FPS)
                else:
                    drv = cmd
                if a.max_lag > 0:
                    drv = np.clip(drv, sim.q - a.max_lag, sim.q + a.max_lag)
                sim.step(drv); maxz = max(maxz, sim.block[2])
                if a.traj:
                    tr.append(np.concatenate([sim.q, drv, sim.block, [sim.block_yaw()], sim.data.geom_xpos[pads].mean(0)] + [v for k in range(1, nb) for v in (sim.block_at(k), [sim.block_yaw(sim.duplos[k])])]))
                if a.sheet and n < 4 and step % 45 == 0:
                    frames.append(np.vstack([cv2.resize(im[c][:, :, ::-1], (240, 180)) for c in cams]))
                if two and two.tick(step):
                    break
            for _ in range(30):
                sim.step(drv)
            if frames:
                strips.append(np.hstack(frames + [np.zeros_like(frames[0])] * (math.ceil(a.steps / 45) - len(frames))))
            if two:
                inb = two.in_bowl(); took = ''.join('abc'[k] for k in range(nb) if inb[k]); end = two.pos()
                outcome = (took or 'none') if told == '-' else 'right' if took == told else 'none' if not took else 'both' if told in took else 'wrong'
                sep = min(math.hypot(p[0] - q[0], p[1] - q[1]) for k, p in enumerate(places) for q in places[k + 1:]); tf, lf = two.first(two.touch), two.first(two.lift)
                rows2.append([len(rows2) + 1, n + 1, told] + [round(v, 4) if k < 2 else round(math.degrees(v), 1) for q in places for k, v in enumerate(q)]
                             + [round(1000 * sep, 1), tf, lf, took, two.deliver_tick, step + 1]
                             + [round(float(v), 4) for k in range(nb) for v in (*end[k], two.maxz[k], np.linalg.norm(end[k][:2] - two.p0[k][:2]))] + [outcome])
                if not a.quiet:
                    print('scene %2d told %s: %s  touched first %-2s lifted first %-2s in the bowl %-2s after %3d ticks  %s' % (
                        n + 1, told, '  '.join('%s %.3f,%.3f' % ('ABC'[k], q[0], q[1]) for k, q in enumerate(places)), tf or '-', lf or '-', took or '-', step + 1, outcome.upper()), flush=True)
                trajs.append(np.vstack([np.array(tr, np.float32).reshape(-1, 15 + 4 * nb), np.full((a.steps - len(tr), 15 + 4 * nb), np.nan, np.float32)]) if a.traj else tr)
                continue
            b1 = sim.block
            ok = bool(np.linalg.norm(b1[:2] - BOWL) < BOWL_R and b1[2] < 0.06); moved = float(np.linalg.norm(b1[:2] - b0[:2]))
            ok_n += ok; lifted_n += maxz > 0.03; touched_n += moved > 0.005 or maxz > 0.03
            rows.append([n + 1, round(bx, 4), round(by, 4), round(math.degrees(byaw), 1), round(b1[0], 4), round(b1[1], 4), round(b1[2], 4), round(maxz, 4), round(moved, 4), int(ok)])
            if not a.quiet:
                print('trial %2d: block %.3f,%.3f yaw %4.0f -> %.3f,%.3f z %.3f  max z %.3f  moved %.3f  %s' % (n + 1, bx, by, math.degrees(byaw), b1[0], b1[1], b1[2], maxz, moved, 'SUCCESS' if ok else 'FAIL'), flush=True)
            trajs.append(tr)
        if a.sheet and strips:
            cv2.imwrite(a.sheet.replace('.png', '_%s.png' % (look.name[:40] or 'scene')), np.vstack(strips))
        if a.traj and second:
            np.savez_compressed(a.traj if len(a.look or ['']) == 1 else a.traj.replace('.npz', '_%s.npz' % (look.name[:40] or 'scene')), traj=np.array(trajs, np.float32),
                                starts=np.array(starts), second=np.array(second), third=np.array(third if third else []), scene=np.array([r[1] for r in rows2]), told=np.array([r[2] for r in rows2]), outcome=np.array([r[-1] for r in rows2]))
        elif a.traj:
            np.savez_compressed(a.traj if len(a.look or ['']) == 1 else a.traj.replace('.npz', '_%s.npz' % (look.name[:40] or 'scene')),
                                traj=np.array(trajs, np.float32), starts=np.array(starts), success=np.array([r[-1] for r in rows]))
        if a.csv:
            import csv
            name = a.csv if len(a.look or ['']) == 1 else a.csv.replace('.csv', '_%s.csv' % (look.name[:40] or 'scene'))
            with open(name, 'w', newline='') as f:
                w = csv.writer(f)
                if second:
                    w.writerow(['trial', 'scene', 'told'] + [k + c for k in 'abc'[:nb] for c in ('x', 'y', 'yaw_deg')] + ['sep_mm', 'touched_first', 'lifted_first', 'in_bowl', 'deliver_tick', 'ticks']
                               + [k + c for k in 'abc'[:nb] for c in ('_x1', '_y1', '_z1', '_max_z', '_moved')] + ['outcome']); w.writerows(rows2)
                else:
                    w.writerow(['trial', 'x0', 'y0', 'yaw_deg', 'x1', 'y1', 'z1', 'max_z', 'moved', 'success']); w.writerows(rows)
        if second:
            c = lambda t, o: sum(r[2] == t and r[-1] == o for r in rows2)          # noqa: E731
            if rows2[0][2] == '-':
                print('RESULT %d blocks, %d scenes, nothing told: in the bowl %s, several %d, none %d   look: %s   driver cap %.1f rad/s lag %.2f   %s' % (
                    nb, len(rows2), ', '.join('%s %d' % (k.upper(), c('-', k)) for k in 'abc'[:nb]), sum(len(r[-1]) > 1 and r[-1] != 'none' for r in rows2), c('-', 'none'),
                    spec or 'scene', a.max_velocity, a.max_lag, looks), flush=True)
            else:
                print('RESULT %d blocks, %d trials: the told block in the bowl %d, another %d, both %d, none %d  (%s)   look: %s   driver cap %.1f rad/s lag %.2f   %s' % (
                    nb, len(rows2), *[sum(r[-1] == o for r in rows2) for o in ('right', 'wrong', 'both', 'none')],
                    '; '.join('told %s: %d, %d, %d, %d' % (t.upper(), *[c(t, o) for o in ('right', 'wrong', 'both', 'none')]) for t in sorted({r[2] for r in rows2})),
                    spec or 'scene', a.max_velocity, a.max_lag, looks), flush=True)
            continue
        print('RESULT %d of %d in the bowl, %d lifted, %d touched   look: %s   driver cap %.1f rad/s lag %.2f   %s' % (ok_n, len(starts), lifted_n, touched_n, spec or 'scene', a.max_velocity, a.max_lag, looks), flush=True)


if __name__ == '__main__':
    main()
