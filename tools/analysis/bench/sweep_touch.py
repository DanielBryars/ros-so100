"""Touch the bare mat by sweeping ONE joint in ONE direction, and record everything.

    python sweep_touch.py <out dir> <list file> [--speed 0.008] [--push 0.06] [--press 0.22] [--lift 0.045] [--aim 0.012] [--retreat 3]

    list lines:  tag  x  y  pitch_deg  [joint: sl | el]  [roll]

Why: the expert's touch test descends vertically, which makes the shoulder lift reverse direction part of
the way down. Its friction then changes sides over about a degree of travel, the readings close on the
command and the loads shift, and at far reach that overlaps the touch (9 Dec 2026). Here the arm is put
in the pose it would have with the jaw tip `aim` above the mat at (x, y), the chosen joint is backed off
until the tip is `lift` higher, and then only that joint is driven forward at a constant rate (tip speed
`speed` m/s) until the summed shoulder-lift and elbow load has gone `push` past zero (the mat carrying the
arm and the motors pressing a little), or has fallen `press` below its free level, whichever is first. No
joint reverses, so before the touch the lag and the loads are steady, and the touch is a clean corner.
The arm goes home between touches, so every touch has the same history.

One CSV per touch: time, phase (0 settle, 1 sweep, 2 retreat), commanded joints, measured joints, loads.
Copy of a desktop scratch script; imports drive.py from ~/claude-scratch.
"""
import os
import sys
import time

import numpy as np

from drive import Arm, NAMES, ik

HOME = np.array([0.0, -1.6, 0.2, 1.25, 0.0, 0.7])
OPEN = 0.7
LOW = np.array([-1.9, -1.7, -1.65, -1.6])


def opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    out, listfile = sys.argv[1], sys.argv[2]
    speed, press, lift, aim, push = opt('--speed', 0.008), opt('--press', 0.22), opt('--lift', 0.045), opt('--aim', 0.012), opt('--push', 0.06)
    retreat = opt('--retreat', 3.0)                          # speed of the way back up, as a multiple of the sweep's
    os.makedirs(out, exist_ok=True)
    a = Arm('follower')
    sim = a.sim
    a.enable(True)
    if not a.move(HOME, speed=0.5, floor=0.015):
        print('cannot reach home'); return
    points = [ln.split() for ln in open(listfile) if ln.strip() and not ln.startswith('#')]
    for n, p in enumerate(points):
        if os.path.exists(os.path.join(out, 'stop')):
            print('stop file found'); break
        tag, x, y, pitch = p[0], float(p[1]), float(p[2]), float(p[3])
        joint = p[4] if len(p) > 4 else 'sl'
        roll = float(p[5]) if len(p) > 5 else 0.0
        j = {'sl': 1, 'el': 2}[joint]
        t0 = time.time()
        q_t, err = ik(sim, np.array([x, y, aim]), pitch, roll, OPEN)
        if err > 0.003:
            print('%s: aim pose unreachable (%.1f mm)' % (tag, err * 1000)); continue
        sim.set(q_t); z0 = sim.tip()[2]
        qq = q_t.copy(); qq[j] += 0.01; sim.set(qq)
        dz = (sim.tip()[2] - z0) / 0.01                     # m of tip height per rad of the swept joint
        if dz > -0.05:
            print('%s: joint %s does not lower the tip here (%.3f m/rad)' % (tag, joint, dz)); continue
        q_s = q_t.copy(); q_s[j] -= lift / -dz
        if q_s[j] < LOW[j] + 0.02:
            print('%s: start pose beyond the joint limit' % tag); continue
        # the whole sweep in the model: no self collision, and nothing but the jaw tip region is lowest
        worst = 0.0; bad = None
        for th in np.arange(0.0, (lift + aim + 0.03) / -dz, 0.01):
            q = q_s.copy(); q[j] += th; sim.set(q)
            if sim.self_contacts():
                bad = 'self collision in the sweep'; break
            worst = min(worst, sim.zmin() - sim.tip()[2])
        if bad is None and worst < -0.004:
            bad = 'another part is %.1f mm below the jaw tip in the sweep' % (-worst * 1000)
        if bad:
            print('%s: refused: %s' % (tag, bad)); continue
        if not a.move(q_s, speed=0.6, floor=0.02, settle=0.3):
            print('%s: move to the start pose refused' % tag); a.move(HOME, speed=0.5, floor=0.015); continue
        rows = []

        def rec(phase, q):
            rows.append([time.time() - t0, phase, *q, *a.q, *a.effort[:6]])

        for _ in range(15):                                  # settle and record the static readings
            a.send(q_s); a.spin(1 / 30); rec(0, q_s)
        hold = 1.0 if np.median([r[2 + 12 + 1] for r in rows]) >= 0 else -1.0
        rate = speed / -dz / 30                              # rad per tick
        th, k, level, lag0, why = 0.0, 0, None, None, None
        while why is None:
            th += rate; k += 1
            q = q_s.copy(); q[j] += th
            a.send(q); a.spin(1 / 30); rec(1, q)
            if k == 50:
                sw = np.array([r for r in rows if r[1] == 1][20:50])
                level = float(np.median(hold * (sw[:, 2 + 12 + 1] + sw[:, 2 + 12 + 2])))
                lag0 = float(np.median(sw[:, 2 + 6 + j] - sw[:, 2 + j]))
            if level is not None:
                last = np.array(rows[-3:])
                drop = level - hold * (last[:, 2 + 12 + 1] + last[:, 2 + 12 + 2])
                if drop.min() > press:
                    why = 'press'
                elif (level - drop).max() < -push:
                    why = 'push'                             # the summed load `push` past zero on three samples running
                elif lag0 - (a.q[j] - q[j]) > np.radians(5.0):
                    why = 'lag'                              # backstop: the joint 5 deg further behind its command than in the free sweep
            sim.set(q)
            if why is None and sim.tip()[2] < -0.03:
                why = 'floor'                                # backstop: the model tip 3 cm below the mat
        back = int(max(10, th / (retreat * rate)))
        for i in range(1, back + 1):                         # the way back up (`--retreat` times the sweep's speed), still recording
            q = q_s.copy(); q[j] += th * (1 - i / back)
            a.send(q); a.spin(1 / 30); rec(2, q)
        with open(os.path.join(out, tag + '.csv'), 'w') as fh:
            fh.write('# tag %s x %.3f y %.3f pitch %.1f roll %.2f joint %s aim %.3f lift %.3f speed %.4f press %.3f push %.3f stop %s dz_per_rad %.4f\n' % (
                tag, x, y, pitch, roll, joint, aim, lift, speed, press, push, why, dz))
            fh.write('t,phase,' + ','.join('cmd_' + nm for nm in NAMES) + ',' + ','.join('meas_' + nm for nm in NAMES) + ',' + ','.join('load_' + nm for nm in NAMES) + '\n')
            for r in rows:
                fh.write('%.3f,%d,' % (r[0], r[1]) + ','.join('%.5f' % v for v in r[2:14]) + ',' + ','.join('%.3f' % v for v in r[14:20]) + '\n')
        sw = np.array([r for r in rows if r[1] == 1])
        sim.set(np.r_[sw[-1, 8:13], OPEN])
        print('%s %d/%d %s x %.2f y %+.2f pitch %.0f joint %s: stop %s after %d ticks, model tip z at stop %+.1f mm, load fell %.3f; %.0f s' % (
            time.strftime('%H:%M:%S'), n + 1, len(points), tag, x, y, pitch, joint, why, k, 1000 * sim.tip()[2],
            (level - hold * (sw[-1, 15] + sw[-1, 16])) if level is not None else float('nan'), time.time() - t0), flush=True)
        a.move(HOME, speed=0.6, floor=0.015, settle=0.2)
    a.move(HOME, speed=0.5, floor=0.015)
    a.node.destroy_node()


if __name__ == '__main__':
    main()
