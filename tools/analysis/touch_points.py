"""Table of the expert's touch tests: where the real jaw tip met the mat, by three estimators.

    python tools/analysis/touch_points.py "outputs/touch_20261209/b1/*.log" [--csv out.csv] [--trace tag]

Each log is one descent of the open gripper onto the bare mat (tools/expert.sh real -p "touch_test:=[x, y]"
-p descent_step:=0.002 [-p pitch_deg:=..]). The command goes down 2 mm per sample until the load guard
fires, a few samples after the touch. Logs from 9 Dec 2026 on carry the measured joints of every sample,
so the model tip height is forward kinematics on those (0.1 mm); older logs carry it rounded to 1 mm.

Where the touch is, three ways, all over the last samples of the descent:
  load   hinge fit (two straight lines meeting at the touch) to the summed shoulder-lift and elbow load:
         level or drifting before, falling after. The main estimator.
  kin    the same hinge fit to the model tip height: it follows the command before the touch and falls
         more slowly after it, since the real tip is then held by the mat.
  elbow  the 8 Dec rule: the sample at which the elbow load alone leaves its level. It fails when the
         load moves from the elbow to the shoulder during free descent (seen at x 0.30 on 9 Dec).

Per touch it also gives the height by which the readings sat below the command just before the touch
(the sag the encoders see) and the ratio of the tip-height slopes after and before the touch (how much
of a commanded millimetre the readings still follow once the tip is held).
"@text" in a log's file name marks a condition, e.g. p10_x30@w200_r1.log for a 200 g weight.
"""
import argparse
import glob
import os
import re
import sys

import mujoco
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.kinematics import JAW_TIP, JOINTS, Kinematics   # noqa: E402

SKIP = 8         # samples at the start of the descent left out of the fits (the arm starting to move)


def elbow_onset(tr):
    el = tr[:, 3]; sm = np.convolve(el, np.ones(3) / 3, mode='same')
    for i in range(20, len(tr) - 2):
        base = np.median(sm[i - 18:i - 5])
        if sm[i] < base - 0.010 and sm[i + 1] < base - 0.010 and el[i + 2] < base - 0.006:
            while i > 10 and sm[i - 1] < base - 0.004:
                i -= 1
            return i
    return None


def hinge(y, ok):
    """Two straight lines meeting at t (in samples, fractional), least squares. Returns (t, value at t,
    slope before, slope after) for the best t whose slopes pass ok(before, after), or None."""
    n = len(y); j = np.arange(n, dtype=float); best = None
    for t in np.arange(3.0, n - 2.0, 0.1):
        A = np.c_[np.ones(n), np.minimum(j - t, 0), np.maximum(j - t, 0)]
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        if ok(c[1], c[2]):
            sse = float(((A @ c - y) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, t, c[0], c[1], c[2])
    return None if best is None else best[1:]


def load(files, kin=None):
    kin = kin or Kinematics(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml'))
    m, d = kin.m, kin.d
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]
    rows, bad = [], []
    for f in files:
        txt = open(f, encoding='utf-8', errors='replace').read()
        tag = os.path.basename(f)[:-4]
        h = re.search(r'touch test at \(([-\d.]+), ([-\d.]+)\)', txt)
        h2 = re.search(r'pitch ([-\d.]+) roll ([-\d.]+) gripper ([-\d.]+)', txt)
        tr = np.array([[float(v) for v in re.findall(r'[-+]\d+\.\d+', ln)] for ln in txt.splitlines() if re.match(r'^\s+[-+]\d\.\d{3} [-+]\d\.\d{3} \|', ln)])
        if h is None or tr.ndim != 2 or len(tr) < 25:
            why = re.search(r'FAILED: (.*)|(unreachable[^\n]*)|(no contact detected)', txt)
            bad.append((tag, why.group(0)[:90] if why else 'no usable trace (%d rows)' % len(tr))); continue
        x, y = float(h.group(1)), float(h.group(2))
        pitch, roll, grip = (float(v) for v in h2.groups()) if h2 else (10.0, 0.0, 0.7)
        joints = tr.shape[1] >= 15
        n = len(tr); w0 = SKIP
        if joints:
            zfk = np.empty(n)
            for i in range(n):
                kin.set(np.r_[tr[i, 5:10], grip]); zfk[i] = kin.point(JAW_TIP)[2]
        else:
            zfk = tr[:, 1].copy()
        hold = 1.0 if np.median(tr[3:12, 2]) >= 0 else -1.0
        step = 1000 * float(np.median(-np.diff(tr[:, 0])))      # commanded descent per sample, mm
        hl = hinge(hold * (tr[w0:, 2] + tr[w0:, 3]), lambda a, b: b < -0.006 and b - a < -0.004)
        hk = hinge(1000 * zfk[w0:], lambda a, b: abs(a + step) < 0.3 * step and b - a > 0.2 * step)
        if hl is None and hk is None:
            bad.append((tag, 'no touch found by either hinge')); continue
        t_load = w0 + hl[0] if hl else np.nan; t_kin = w0 + hk[0] if hk else np.nan
        z_load = float(np.interp(t_load, np.arange(n), zfk)) if hl else np.nan
        z_kin = hk[1] / 1000 if hk else np.nan
        t = t_kin if hk else t_load      # the pose and the sag are taken at the kinematic hinge when there is one
        ie = elbow_onset(tr)
        # the pose at the touch: measured joints interpolated to the hinge, or IK at the touch height for old logs
        if joints:
            i0 = int(np.floor(t)); fr = t - i0
            q = np.r_[tr[i0, 5:10] * (1 - fr) + tr[min(i0 + 1, n - 1), 5:10] * fr, grip]
            qc = tr[i0, 10:15] * (1 - fr) + tr[min(i0 + 1, n - 1), 10:15] * fr
        else:
            q, _ = kin.ik([x, y, z_load], pitch, roll, grip); qc = np.full(5, np.nan)
        kin.set(q); d.qvel[:] = 0; mujoco.mj_forward(m, d)
        tip = kin.point(JAW_TIP); _, R = kin.gripper_pose()
        jacp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jacp, None, tip, kin.gripper)
        i1 = int(np.floor(t))
        sag = float(np.mean((zfk - tr[:, 0])[max(0, i1 - 5):i1 + 1]))
        rows.append(dict(tag=tag, cond=tag.split('@')[1].split('_')[0] if '@' in tag else '', x=x, y=y, pitch=pitch, joints=joints, n=n, t=t,
                         z_load=z_load, z_kin=z_kin, z_elbow=float(zfk[ie]) if ie is not None else np.nan, z_cmd=float(np.interp(t, np.arange(n), tr[:, 0])),
                         tip=tip.copy(), zmin=kin.zmin() - tip[2], axis=float(np.degrees(np.arccos(np.clip(-(R @ [0, 0, -1.0])[2], -1, 1)))),
                         q=q[:5].copy(), q_cmd=qc, Jz=jacp[2, dof][:5].copy(), tau=d.qfrc_bias[dof][:5].copy(), sag=sag,
                         follow=(hk[3] / hk[2]) if hk else np.nan, after=n - 1 - t, t_load=t_load, t_kin=t_kin, hold=hold, tr=tr, zfk=zfk, w0=w0))
    return rows, bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--trace', default=None, help='print the rows around the touch for logs whose tag contains this')
    args = ap.parse_args()
    rows, bad = load(sorted(sum([glob.glob(a) for a in args.logs], [])))
    print('model tip height at the real touch (mm), by estimator; sag = readings below the command just before the touch (mm); follow = slope of the readings after / before the touch')
    print('tag                    x      y    pitch |  load    kin   elbow | lowest-tip  axis |  sag   follow  samples after')
    for r in rows:
        print('%-20s %5.2f %+5.2f  %4.0f  | %+5.1f  %+5.1f  %+5.1f |   %+4.1f     %4.1f | %+5.1f  %5.2f   %4.1f' % (
            r['tag'], r['x'], r['y'], r['pitch'], 1000 * r['z_load'], 1000 * r['z_kin'], 1000 * r['z_elbow'], 1000 * r['zmin'], r['axis'], 1000 * r['sag'], r['follow'], r['after']))
    for tag, why in bad:
        print('%-20s -- %s' % (tag, why))
    print('\ncondition                        n   load: mean   sd   range          kin: mean   sd     sag    follow   reach')
    for k in sorted({(r['cond'], r['pitch'], r['y'], r['x']) for r in rows}):
        s = [r for r in rows if (r['cond'], r['pitch'], r['y'], r['x']) == k]
        z = np.array([1000 * r['z_load'] for r in s]); zk = np.array([1000 * r['z_kin'] for r in s])
        print('%-6s pitch %2.0f  y %+.2f x %.2f   %d   %+5.1f      %4.1f  %+5.1f..%+5.1f    %+5.1f     %4.1f   %+5.1f   %5.2f    %.3f' % (
            k[0] or '-', k[1], k[2], k[3], len(s), z.mean(), z.std(), z.min(), z.max(), np.nanmean(zk), np.nanstd(zk),
            np.mean([1000 * r['sag'] for r in s]), np.nanmean([r['follow'] for r in s]), np.hypot(k[3], k[2])))
    if args.csv:
        with open(args.csv, 'w', newline='\n') as fh:
            fh.write('tag,cond,x,y,pitch,z_load_mm,z_kin_mm,z_elbow_mm,lowest_minus_tip_mm,tip_x,tip_y,axis_deg,sag_mm,follow,' + ','.join('q%d' % j for j in range(1, 6)) + ',' +
                     ','.join('Jz%d' % j for j in range(1, 6)) + ',' + ','.join('tau%d' % j for j in range(1, 6)) + '\n')
            for r in rows:
                fh.write('%s,%s,%.3f,%.3f,%.1f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.2f,%.2f,%.3f,' % (
                    r['tag'], r['cond'], r['x'], r['y'], r['pitch'], 1000 * r['z_load'], 1000 * r['z_kin'], 1000 * r['z_elbow'], 1000 * r['zmin'], r['tip'][0], r['tip'][1], r['axis'], 1000 * r['sag'], r['follow']) +
                    ','.join('%.4f' % v for v in np.r_[r['q'], r['Jz'], r['tau']]) + '\n')
        print('wrote', args.csv)
    if args.trace:
        for r in rows:
            if args.trace in r['tag']:
                print('\n%s: hinges at sample %.1f (load) and %.1f (kin) of %d' % (r['tag'], r['t_load'], r['t_kin'], r['n']))
                print('      z_cmd   z_fk     sl      el      wf    sl+el')
                for j in range(max(0, int(r['t']) - 14), r['n']):
                    t = r['tr'][j]
                    print(' %s %+.3f  %+.4f | %+.3f %+.3f %+.3f  %+.3f' % ('>' if j == int(round(r['t'])) else ' ', t[0], r['zfk'][j], t[2], t[3], t[4], t[2] + t[3]))
