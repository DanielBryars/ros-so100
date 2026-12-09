"""Added-weight test on the sweep touches: does a known mass on the arm raise the touch height as joint
compliance says it should?

    python tools/analysis/sweep_points.py "outputs/touch_20261209/weight/*.csv" --csv outputs/touch_20261209/weight/points.csv
    python tools/analysis/sweep_weight.py outputs/touch_20261209/weight/points.csv --base w0a,w0b --load w73:0.073 --load w146:0.146
                                          [--at 0.045,0.025] [--c 0.048,0.073]

Conditions are the @text of the file names (sweep_points.py). --base: the conditions without a weight, run
before and after; --load cond:kg, one per weighted condition. --at: where the mass sits on the wrist piece
(the part between the wrist-flex pivot and the wrist-roll joint): metres past the pivot along the gripper,
and metres out from the gripper's axis on the face that looks away from the base. --c: the compliances
(rad per N m) of the shoulder lift and the elbow that the prediction uses (E18's fit to the give).

Per aimed x: touch height (model's lowest gripper vertex at the touch), no-load height and give for every
condition; the change of each loaded condition from the mean of the base conditions; and the prediction

    change = sum over lift, elbow of  c x (gravity torque of the mass on that joint) x (-Jz of the tip),

with the joints and Jz of the base touches at that x and the mass's lever arms from the MuJoCo model. A
fixed error (joint zero, geometry, mat height) predicts no change at all. Also: the two base conditions
against each other (drift); the compliances that fit the measured changes best, and the sag of the bare
arm under its own weight that they imply if they hold down to no load; and the free load of the lift and
elbow motors on the way down against the torque the mass adds (what a unit of motor load is worth).
"""
import argparse
import csv
import os
import sys

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.kinematics import JAW_TIP, JOINTS, Kinematics   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('points')
ap.add_argument('--base', default='w0a,w0b')
ap.add_argument('--load', action='append', default=[])
ap.add_argument('--at', default='0.045,0.025')
ap.add_argument('--c', default='0.048,0.073')
args = ap.parse_args()
base = [b for b in args.base.split(',') if b]
loads = [(s.split(':')[0], float(s.split(':')[1])) for s in args.load]
along, out = (float(v) for v in args.at.split(','))
c_sl, c_el = (float(v) for v in args.c.split(','))

R = [r for r in csv.DictReader(open(args.points)) if r['joint'] == 'sl']
conds = [c for c in base + [k for k, _ in loads] if any(r['cond'] == c for r in R)]
xs = sorted({float(r['x']) for r in R if r['cond'] in conds})


def val(r):
    """(touch, no load, give) of one sweep, lowest vertex, mm; touch left out if the two corners disagree."""
    off = float(r['touch_lowest_mm']) - float(r['touch_tip_mm'])
    touch = float(r['touch_lowest_mm']) if abs(float(r['loadcorner_tip_mm']) - float(r['touch_tip_mm'])) <= 3.0 else np.nan
    noload = float(r['noload_mid_mm']) + off
    return np.array([touch, noload, touch - noload])


def rows(cond, x):
    return [r for r in R if r['cond'] == cond and abs(float(r['x']) - x) < 1e-6]


def mean(cond, x):
    v = [val(r) for r in rows(cond, x)]
    return np.nanmean(v, axis=0) if v else np.full(3, np.nan)


print('%d shoulder-lift sweeps; conditions %s' % (sum(r['cond'] in conds for r in R), ', '.join('%s (%d)' % (c, sum(r['cond'] == c for r in R)) for c in conds)))
dif = [abs(val(a)[0] - val(b)[0]) for c in conds for x in xs for a, b in [rows(c, x)[:2]] if len(rows(c, x)) >= 2]
if dif:
    print('two sweeps of the same condition at the same x: touch differs by %.2f mm in the median, %.2f at most (%d pairs)' % (np.nanmedian(dif), np.nanmax(dif), len(dif)))
for i, name in enumerate(('touch height', 'no-load height', 'give (touch - no load)')):
    print('\n%s, mm        ' % name + ''.join('%9s' % ('x %.2f' % x) for x in xs))
    for c in conds:
        print('   %-22s' % c + ''.join('%9.2f' % mean(c, x)[i] for x in xs))
if len([b for b in base if b in conds]) == 2:
    d = np.array([mean(base[1], x) - mean(base[0], x) for x in xs])
    print('\ndrift, %s - %s, mm   ' % (base[1], base[0]) + '   touch ' + ' '.join('%+.2f' % v for v in d[:, 0]) + '   no load ' + ' '.join('%+.2f' % v for v in d[:, 1]))

# the mass's lever arms on the lift and the elbow, and the tip's Jz, at the base touches
kin = Kinematics(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml')); m, d = kin.m, kin.d
jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)                    # noqa: E731
dof = [m.jnt_dofadr[jid(n)] for n in JOINTS]; wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'wrist')
kin.set(np.array([0.0, -1.7, 1.64, 1.19, 0.0, 0.7])); mujoco.mj_forward(m, d)           # folded, gripper sloping down and forward
pw = d.xanchor[jid('wrist_flex')].copy(); a = d.xaxis[jid('wrist_roll')].copy()
a = a if a @ (kin.point(JAW_TIP) - pw) > 0 else -a
n = np.array([0, 0, 1.0]) - a[2] * a; n /= np.linalg.norm(n)                           # the face that looks up in this pose
local = d.xmat[wb].reshape(3, 3).T @ (pw + along * a + out * n - d.xpos[wb])
arms, own = {}, {}
for x in xs:
    rr = [r for b in base for r in rows(b, x)] or [r for c in conds for r in rows(c, x)]
    q = np.array([np.mean([float(r['q%d' % i]) for r in rr]) for i in range(1, 6)] + [0.7]); kin.set(q); mujoco.mj_forward(m, d)
    jt = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jt, None, kin.point(JAW_TIP), kin.gripper)
    p = d.xpos[wb] + d.xmat[wb].reshape(3, 3) @ local; jm = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jm, None, p, wb)
    tq = -9.81 * jm[2, dof]                                                            # N m per kg on each joint
    arms[x] = (1000 * tq[1] * -jt[2, dof][1], 1000 * tq[2] * -jt[2, dof][2], tq, p[2])  # mm of touch height per kg per unit compliance
    own[x] = (1000 * np.mean([float(r['tau2']) * float(r['Jz2']) for r in rr]), 1000 * np.mean([float(r['tau3']) * float(r['Jz3']) for r in rr]))   # the same for the arm's own weight
print('\nmass taken to sit %.0f mm past the wrist pivot and %.0f mm out from the gripper axis; at the touch that is %s mm above the mat' % (
    1000 * along, 1000 * out, ' '.join('%.0f' % (1000 * arms[x][3]) for x in xs)))
print('prediction with compliance %.3f (lift) and %.3f (elbow) rad per N m' % (c_sl, c_el))
A, b = [], []
for cond, kg in loads:
    if cond not in conds:
        continue
    b0 = np.array([np.nanmean([mean(bb, x) for bb in base if bb in conds], axis=0) for x in xs])
    ch = np.array([mean(cond, x) for x in xs]) - b0
    pred = np.array([kg * (c_sl * arms[x][0] + c_el * arms[x][1]) for x in xs])
    print('\n%s (%.0f g), change from the no-weight mean, mm' % (cond, 1000 * kg) + ''.join('%9s' % ('x %.2f' % x) for x in xs))
    print('   touch height          ' + ''.join('%+9.2f' % v for v in ch[:, 0]))
    print('   predicted             ' + ''.join('%+9.2f' % v for v in pred))
    print('   measured / predicted  ' + ''.join('%9.2f' % v for v in ch[:, 0] / pred))
    print('   no-load height        ' + ''.join('%+9.2f' % v for v in ch[:, 1]) + '    (predicted 0)')
    print('   give                  ' + ''.join('%+9.2f' % v for v in ch[:, 2]))
    print('   added torque, N m     ' + ''.join('%9s' % ('%.2f/%.2f' % (kg * arms[x][2][1], kg * arms[x][2][2])) for x in xs) + '    (lift/elbow)')
    for x, v in zip(xs, ch[:, 0]):
        if np.isfinite(v):
            A.append([kg * arms[x][0], kg * arms[x][1]]); b.append(v)
if len(b) >= 3:
    A, b = np.array(A), np.array(b)
    for name, cols in (('lift and elbow', [0, 1]), ('lift alone', [0]), ('elbow alone', [1])):
        f = lsq_linear(A[:, cols], b, bounds=(0, np.inf)); res = b - A[:, cols] @ f.x
        print('%scompliance fitted to the %d changes, %s: %s rad per N m, residual rms %.2f mm' % ('\n' if cols == [0, 1] else '', len(b), name, ', '.join('%.3f' % v for v in f.x), np.sqrt((res ** 2).mean())))
        if cols == [0, 1]:
            best = f.x
    print('change per kg of mass at each x (straight line through zero in the load would give the same figure for every load): ' + '; '.join(
        '%s %s' % (cond, ' '.join('%.0f' % ((mean(cond, x)[0] - np.nanmean([mean(bb, x)[0] for bb in base if bb in conds])) / kg) for x in xs)) for cond, kg in loads if cond in conds))
    t0 = [np.nanmean([mean(bb, x)[0] for bb in base if bb in conds]) for x in xs]
    print('\nif that compliance holds down to no load, the bare arm sags under its own weight by (mm)' + ''.join('%7.1f' % abs(best[0] * own[x][0] + best[1] * own[x][1]) for x in xs))
    print('                                      of a touch height without a weight of      (mm)' + ''.join('%7.1f' % v for v in t0))
    # what a unit of motor load is worth: free load on the way down against the torque the mass adds
    for j, name in ((2, 'lift'), (3, 'elbow')):
        T, L = [], []
        for x in xs:
            l0 = np.mean([float(r['loadfree%d' % j]) for b_ in base for r in rows(b_, x)])
            for cond, kg in loads:
                if rows(cond, x):
                    T.append(kg * abs(arms[x][2][j - 1])); L.append(np.mean([float(r['loadfree%d' % j]) for r in rows(cond, x)]) - l0)
        k = float(np.dot(T, L) / np.dot(T, T))
        print('%s motor: free load on the way down rises by %.3f per N m of added torque (%d points, residual sd %.4f); without a weight it reads %s at x %s' % (
            name, k, len(T), np.std(np.array(L) - k * np.array(T)), ' '.join('%.3f' % np.mean([float(r['loadfree%d' % j]) for b_ in base for r in rows(b_, x)]) for x in xs), ' '.join('%.2f' % x for x in xs)))
