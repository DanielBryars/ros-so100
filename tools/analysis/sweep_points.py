"""Table of single-joint sweep touches (tools/analysis/bench/sweep_touch.py).

    python tools/analysis/sweep_points.py "outputs/touch_20261209/s1/*.csv" [--csv out.csv] [--trace tag]

In a sweep only one joint moves, at a constant rate and in one direction, so before the touch the model
tip (forward kinematics on the measured joints) keeps a constant distance from where the commands put it,
and the loads are level. The touch is the corner where that changes: the real tip is held by the mat, and
the readings only move on as far as the arm gives. Per touch:

  touch     model height at the corner of (measured - commanded) model tip height: of the fixed-jaw tip
            point (JAW_TIP) and of the lowest vertex of the gripper's meshes at that orientation, which is
            the part of the model that would touch first. If model and arm agreed both would be about 0.
            The lowest vertex is the number to compare across pitches.
  load      the tip height at the corner of the summed shoulder-lift and elbow load (level, then falling):
            a second estimate of the same instant, from the motors instead of the encoders.
  unloaded  model tip height when that summed load has fallen to zero.
  end       model tip height where the sweep stopped (the load `push` past zero): by then the mat carries
            the arm. What is left of the touch height here did not go away with the load.
  follow    how far the readings still move per commanded millimetre once the tip is held (first 25
            samples after the touch, and the last 40 of the sweep).
  lift-off  the same corner on the way back up (the retreat is three times faster by default): the height where
            the tip leaves the mat. Touch and lift-off are the two moments with no force on the tip.
  no load   model tip height at which the swept joint's motor carries nothing. While the tip is held the
            tip height is close to a straight line in that motor's load, on the way down and on the way
            up; the two lines differ by the joint's friction (the motor brakes on the way down and drives
            on the way up), so the height at zero load is given for each and for the line midway between
            them. Touch minus this is the part of the touch height that goes with the load; this itself
            is the part that does not. Only meaningful for the joint that carries the give (see E18).

A corner is where the straight line through the first 45 samples of the change meets the straight line
through the 80 samples before it. The change is not quite straight (it is fastest at first), so this reads
the touch 0.5 to 1 mm high; the two corners agree with each other to about 0.2 mm. "@text" in a file name marks a condition, e.g. sl_p10_y+00_x30@w200_r1.csv.
"""
import argparse
import glob
import os
import sys

import mujoco
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.kinematics import JAW_TIP, JOINTS, Kinematics   # noqa: E402

SKIP = 20        # sweep samples left out at the start (the joint starting to move)


N_FIT, N_PRE = 45, 80      # samples fitted after and before a corner; shorter windows lock onto the lift joint's stick-slip steps at far reach


def corner(sig, min_bend, skip=SKIP, n_fit=None, n_pre=None):
    """sig runs along one straight line and then rises away from it. Returns (fractional sample where a
    straight line through the first n_fit samples of the rise meets the line through the n_pre samples
    before it, slope before, slope after), or None. min_bend is the least change of slope taken for a
    corner (signal units per sample)."""
    n_fit, n_pre = n_fit or N_FIT, n_pre or N_PRE
    n = len(sig); j = np.arange(n, dtype=float); best = None
    for t in np.arange(skip + 20.0, n - 10.0, 1.0):        # coarse: two lines meeting at t, least squares over the whole sweep
        A = np.c_[np.ones(n - skip), np.minimum(j[skip:] - t, 0), np.maximum(j[skip:] - t, 0)]
        c = np.linalg.lstsq(A, sig[skip:], rcond=None)[0]
        if c[2] - c[1] > min_bend:
            sse = float(((A @ c - sig[skip:]) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, t)
    if best is None:
        return None
    t = t0 = best[1]; c1 = c2 = (0.0, 0.0)
    for _ in range(20):
        a0, a1 = int(max(skip, t - n_pre)), int(max(skip + 10, t - 4))
        b0 = int(max(skip + 10, np.ceil(t))); b1 = int(min(n, b0 + n_fit))
        if b1 - b0 < 8 or a1 - a0 < 8:
            break
        c1 = np.polyfit(j[a0:a1], sig[a0:a1], 1); c2 = np.polyfit(j[b0:b1], sig[b0:b1], 1)
        if c2[0] - c1[0] < 0.5 * min_bend:
            break
        t_new = float(np.clip((c1[1] - c2[1]) / (c2[0] - c1[0]), skip + 12, n - 8))
        if abs(t_new - t) < 0.05:
            t = t_new; break
        t = 0.5 * (t + t_new)
    if abs(t - t0) > 40:
        return None
    return t, float(c1[0]), float(c2[0])


def load(files, kin=None):
    kin = kin or Kinematics(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml'))
    m, d = kin.m, kin.d
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]
    rows, bad = [], []
    for f in files:
        tag = os.path.basename(f)[:-4]
        head = open(f).readline().split()
        if not head or head[0] != '#':             # not a sweep file (e.g. a table written here with --csv)
            continue
        meta = dict(zip(head[1::2], head[2::2]))
        a = np.loadtxt(f, delimiter=',', skiprows=2)
        sw = a[a[:, 1] == 1]
        if len(sw) < 80:
            bad.append((tag, 'sweep too short (%d samples, stop %s)' % (len(sw), meta.get('stop')))); continue
        cmd, meas, eff = sw[:, 2:8], sw[:, 8:14], sw[:, 14:20]
        n = len(sw); idx = np.arange(n)
        grip = float(np.median(cmd[:, 5]))
        fk = np.empty((n, 6))                   # tip x, y, z, lowest vertex z, jaw axis from vertical; tip z of the commanded joints
        for i in range(n):
            kin.set(np.r_[cmd[i, :5], grip]); fk[i, 5] = kin.point(JAW_TIP)[2]
            kin.set(np.r_[meas[i, :5], grip]); p = kin.point(JAW_TIP); _, R = kin.gripper_pose()
            fk[i, :5] = [*p, kin.zmin(), np.degrees(np.arccos(np.clip(-(R @ [0, 0, -1.0])[2], -1, 1)))]
        z, zc, low = 1000 * fk[:, 2], 1000 * fk[:, 5], 1000 * fk[:, 3]
        hold = 1.0 if np.median(eff[SKIP:SKIP + 30, 1]) >= 0 else -1.0
        S = hold * (eff[:, 1] + eff[:, 2])
        ck = corner(z - zc, 0.03)               # mm per sample; the free descent is about 0.27
        cl = corner(-S, 0.0006)
        if ck is None:
            bad.append((tag, 'no corner in the tip height (stop %s)' % meta.get('stop'))); continue
        t = ck[0]; t_load = cl[0] if cl else np.nan

        def before(tt, col):                    # the straight line through the 40 samples before tt, at tt
            if not np.isfinite(tt):
                return np.nan, np.nan
            k = np.arange(int(max(SKIP, tt - 40)), int(tt))
            c = np.polyfit(k, col[k], 1)
            return float(np.polyval(c, tt)), float(c[0])
        tip, rate = before(t, z); lowest, _ = before(t, low); tip_l, _ = before(t_load, z)
        at = lambda tt, col: float(np.interp(tt, idx, col))     # noqa: E731
        Ss = np.convolve(S, np.ones(5) / 5, mode='same'); zs = np.convolve(z, np.ones(5) / 5, mode='same')
        un = np.where((idx > t) & (idx < n - 2) & (Ss <= 0))[0]
        k1 = np.arange(int(np.ceil(t)), int(min(n, np.ceil(t) + 25))); k2 = np.arange(max(int(np.ceil(t)), n - 40), n)
        i0 = int(np.floor(t)); fr = t - i0
        q = np.r_[meas[i0, :5] * (1 - fr) + meas[min(i0 + 1, n - 1), :5] * fr, grip]
        kin.set(q); d.qvel[:] = 0; mujoco.mj_forward(m, d)
        jacp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jacp, None, kin.point(JAW_TIP), kin.gripper)
        free = slice(SKIP, max(SKIP + 10, i0 - 5))
        j = {'sl': 1, 'el': 2}[meta['joint']]
        Sj = hold * eff[:, j]                   # the swept joint's load, positive when it holds the arm up
        kd = np.arange(int(np.ceil(t)) + 3, n)
        down = np.polyfit(Sj[kd], z[kd], 1) if len(kd) > 15 and np.ptp(Sj[kd]) > 0.02 else (np.nan, np.nan)
        up_a = a[a[:, 1] == 2]; lift = z_up = zero_up = zero_mid = np.nan; up = (np.nan, np.nan)
        if len(up_a) > 40:
            zu, zuc = np.empty(len(up_a)), np.empty(len(up_a))
            for i in range(len(up_a)):
                kin.set(np.r_[up_a[i, 2:7], grip]); zuc[i] = 1000 * kin.point(JAW_TIP)[2]
                kin.set(np.r_[up_a[i, 8:13], grip]); zu[i] = 1000 * kin.point(JAW_TIP)[2]
            fast = float(np.median(np.abs(np.diff(up_a[:, 2 + j]))) / max(1e-9, np.median(np.abs(np.diff(cmd[SKIP:, j])))))   # the way up is this many times faster
            cu = corner((zu - zuc)[::-1], 0.03 * fast, skip=2, n_fit=int(round(N_FIT / fast)), n_pre=int(round(N_PRE / fast)))      # backwards in time: free, then held
            if cu is not None:
                lift = len(up_a) - 1 - cu[0]                                  # sample of the retreat at which the tip leaves the mat
                kf = np.arange(int(np.ceil(lift)) + 1, min(len(up_a), int(np.ceil(lift)) + 1 + int(round(75 / fast))))
                if len(kf) > 6:
                    z_up = float(np.polyval(np.polyfit(kf, zu[kf], 1), lift))
                Su = hold * up_a[:, 14 + j]
                ku = np.arange(int(round(18 / fast)), int(lift))        # after the joint has turned round, until the tip leaves
                if len(ku) > 8 and np.ptp(Su[ku]) > 0.02:
                    up = np.polyfit(Su[ku], zu[ku], 1)
                    zero_up = float(up[1])
                    if np.isfinite(down[0]):
                        zero_mid = float((down[1] * up[0] + up[1] * down[0]) / (up[0] + down[0]))
        rows.append(dict(tag=tag, cond=tag.split('@')[1].split('_')[0] if '@' in tag else '', x=float(meta['x']), y=float(meta['y']), pitch=float(meta['pitch']),
                         joint=meta['joint'], stop=meta.get('stop'), n=n, t=t, t_load=t_load,
                         tip=tip, low=lowest, tip_load=tip_l,
                         tip_unl=float(zs[un[0]]) if len(un) else np.nan, tip_end=float(np.mean(z[-3:])), S_end=float(np.mean(S[-3:])),
                         tip_up=z_up, zero_down=float(down[1]), zero_up=zero_up, zero_mid=zero_mid, slope_down=float(down[0]), slope_up=float(up[0]),
                         follow=float(np.polyfit(k1, z[k1], 1)[0]) / rate if len(k1) > 8 else np.nan,
                         follow_late=float(np.polyfit(k2, z[k2], 1)[0]) / rate if len(k2) > 8 else np.nan,
                         rate=rate, tx=at(t, fk[:, 0]), ty=at(t, fk[:, 1]), axis=at(t, fk[:, 4]),
                         q=q[:5].copy(), Jz=jacp[2, dof][:5].copy(), tau=d.qfrc_bias[dof][:5].copy(),
                         lag_free=np.degrees(np.median(meas[free, :5] - cmd[free, :5], axis=0)), lag_end=np.degrees(np.mean(meas[-3:, :5] - cmd[-3:, :5], axis=0)),
                         load_free=np.median(eff[free, :5], axis=0), level=float(np.median(S[free])), sw=sw, fk=fk, S=S))
    return rows, bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--trace', default=None)
    args = ap.parse_args()
    rows, bad = load(sorted(sum([glob.glob(a) for a in args.files], [])))
    print('model heights in mm (see the docstring); free = before the touch')
    print('tag                       x      y   pitch jt | touch: tip lowest | load: tip | lift-off | no load: down   up  mid | unloaded  end | follow: first late | at x      y    axis | free lag sl    el (deg) | free load sl    el')
    for r in rows:
        print('%-24s %5.2f %+5.2f  %3.0f  %s |      %+5.1f  %+5.1f |     %+5.1f |   %+5.1f  |         %+5.1f %+5.1f %+5.1f |   %+5.1f  %+5.1f |         %4.2f  %4.2f | %.3f %+.3f %4.1f |     %+5.2f %+5.2f      | %+.3f %+.3f' % (
            r['tag'], r['x'], r['y'], r['pitch'], r['joint'], r['tip'], r['low'], r['tip_load'], r['tip_up'], r['zero_down'], r['zero_up'], r['zero_mid'], r['tip_unl'], r['tip_end'], r['follow'], r['follow_late'],
            r['tx'], r['ty'], r['axis'], r['lag_free'][1], r['lag_free'][2], r['load_free'][1], r['load_free'][2]))
    for tag, why in bad:
        print('%-24s -- %s' % (tag, why))
    print('\ncondition                                      n   touch, lowest vertex: mean   sd   range       | tip: touch  load-corner  unloaded | follow')
    for k in sorted({(r['cond'], r['joint'], r['pitch'], r['y'], r['x']) for r in rows}):
        s = [r for r in rows if (r['cond'], r['joint'], r['pitch'], r['y'], r['x']) == k]
        lo = np.array([r['low'] for r in s])
        print('%-6s %s pitch %2.0f  y %+.2f x %.2f (reach %.3f)  %d                      %+5.1f  %4.1f  %+5.1f..%+5.1f |     %+5.1f     %+5.1f      %+5.1f  |  %4.2f' % (
            k[0] or '-', k[1], k[2], k[3], k[4], np.hypot(k[4], k[3]), len(s), lo.mean(), lo.std(), lo.min(), lo.max(),
            np.mean([r['tip'] for r in s]), np.nanmean([r['tip_load'] for r in s]), np.nanmean([r['tip_unl'] for r in s]), np.mean([r['follow'] for r in s])))
    if args.csv:
        with open(args.csv, 'w', newline='\n') as fh:
            fh.write('tag,cond,joint,x,y,pitch,touch_lowest_mm,touch_tip_mm,loadcorner_tip_mm,liftoff_tip_mm,noload_down_mm,noload_up_mm,noload_mid_mm,slope_down,slope_up,unloaded_tip_mm,end_tip_mm,end_load,follow,follow_late,touch_x,touch_y,axis_deg,level,' +
                     ','.join('%s%d' % (nm, i) for nm in ('q', 'Jz', 'tau', 'lagfree', 'lagend', 'loadfree') for i in range(1, 6)) + '\n')
            for r in rows:
                fh.write('%s,%s,%s,%.3f,%.3f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.2f,%.2f,%.4f,%.3f,%.3f,%.4f,%.4f,%.2f,%.4f,' % (
                    r['tag'], r['cond'], r['joint'], r['x'], r['y'], r['pitch'], r['low'], r['tip'], r['tip_load'], r['tip_up'], r['zero_down'], r['zero_up'], r['zero_mid'], r['slope_down'], r['slope_up'], r['tip_unl'], r['tip_end'], r['S_end'], r['follow'], r['follow_late'], r['tx'], r['ty'], r['axis'], r['level']) +
                    ','.join('%.4f' % v for v in np.r_[r['q'], r['Jz'], r['tau'], r['lag_free'], r['lag_end'], r['load_free']]) + '\n')
        print('wrote', args.csv)
    if args.trace:
        for r in rows:
            if args.trace in r['tag']:
                sw, fk = r['sw'], r['fk']
                print('\n%s: corner at sample %.1f (tip height) and %.1f (load) of %d; every 3rd sample' % (r['tag'], r['t'], r['t_load'], r['n']))
                print('  k   tip z  lowest  -cmd   lag sl  lag el  lag wf (deg) | load sl    el     wf')
                for i in range(0, r['n'], 3):
                    lg = np.degrees(sw[i, 8:13] - sw[i, 2:7])
                    print('%s%3d  %+5.1f  %+5.1f  %+5.1f  %+5.2f  %+5.2f  %+5.2f       | %+.3f %+.3f %+.3f' % ('>' if abs(i - r['t']) < 1.5 else ' ', i, 1000 * fk[i, 2], 1000 * fk[i, 3], 1000 * (fk[i, 2] - fk[i, 5]), lg[1], lg[2], lg[3], sw[i, 15], sw[i, 16], sw[i, 17]))
