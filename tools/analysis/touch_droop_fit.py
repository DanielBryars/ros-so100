"""Touch tests: shape of the model-versus-real jaw height difference, and a 3D figure of it.

    python tools/analysis/touch_droop_fit.py "outputs/touch_20261208/fine/*.log" [--plot out.png]

For each touch (see touch_droop.py for how the touch is found) the arm pose is rebuilt by the expert's IK
at the model tip position, and MuJoCo gives the gravity torque on each joint and how far the tip moves
per radian of each joint (Jz). Candidate shapes are then fitted to the 14 height differences:

  - in reach alone: a straight line, a curve through zero, a fixed tilt about the base axis
  - with a sideways term: does the side of the table matter at the same reach
  - compliance: each joint gives by c x its gravity torque (c >= 0), unseen by its encoder
  - fixed errors: a constant angle error on a joint and/or a constant height error

and compared by the residual sd and the leave-one-out error (which penalises extra parameters).
"""
import argparse
import glob
import os
import re
import sys

import mujoco
import numpy as np
from scipy.optimize import nnls

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.kinematics import JAW_TIP, JOINTS, Kinematics   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('logs', nargs='+')
ap.add_argument('--plot', default=None)
ap.add_argument('--pitch', type=float, default=10.0, help="the touch test's pitch_deg")
args = ap.parse_args()

rows = []
for f in sorted(sum([glob.glob(a) for a in args.logs], [])):
    txt = open(f, encoding='utf-8', errors='replace').read()
    m = re.search(r'touch test at \(([-\d.]+), ([-\d.]+)\)', txt)
    tr = np.array([[float(v) for v in re.findall(r'[-+]\d+\.\d+', ln)] for ln in txt.splitlines() if re.match(r'^\s+[-+]\d\.\d{3} [-+]\d\.\d{3} \|', ln)])
    if m is None or len(tr) < 25:
        continue
    el = tr[:, 3]; sm = np.convolve(el, np.ones(3) / 3, mode='same'); on = None
    for i in range(20, len(tr) - 2):
        base = np.median(sm[i - 18:i - 5])
        if sm[i] < base - 0.010 and sm[i + 1] < base - 0.010 and el[i + 2] < base - 0.006:
            on = i; break
    if on is None:
        continue
    while on > 10 and sm[on - 1] < base - 0.004:
        on -= 1
    after = tr[on:]      # the samples from the touch to the load guard: how far the readings still move as the table takes the load
    rows.append((float(m.group(1)), float(m.group(2)), tr[on, 1], after[0, 1] - after[-1, 1], after[0, 2] - after[-1, 2], after[0, 3] - after[-1, 3], np.median(tr[8:20, 2]), np.median(tr[8:20, 3])))
T = np.array(rows); x, y, dz = T[:, 0], T[:, 1], 1000 * T[:, 2]
r = np.hypot(x, y)

kin = Kinematics(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml')); m, d = kin.m, kin.d
dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS]
F = []
for xi, yi, zi in zip(x, y, T[:, 2]):
    q, err = kin.ik([xi, yi, zi], args.pitch, 0.0, 0.5)
    kin.set(q); d.qvel[:] = 0; mujoco.mj_forward(m, d)
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, None, kin.point(JAW_TIP), kin.gripper)
    mom = sum(m.body_mass[b] * 9.81 * np.hypot(*d.xipos[b][:2]) for b in kin.moving)   # moment of the arm about the base axis, N m
    F.append([*jacp[2, dof][:4], *d.qfrc_bias[dof][:4], mom])
F = np.array(F); Jz_sl, Jz_el, Jz_wf = F[:, 1], F[:, 2], F[:, 3]; t_sl, t_el, t_wf = F[:, 5], F[:, 6], F[:, 7]

print('x     y     reach  height diff (mm)  gravity torque N m: lift elbow   after the touch, to the load guard: readings fell by (mm), lift load by, elbow load by')
for i in range(len(T)):
    print('%.2f  %.2f  %.3f  %5.1f             %5.2f %5.2f                %4.1f  %+.3f  %+.3f' % (x[i], y[i], r[i], dz[i], -t_sl[i], -t_el[i], 1000 * T[i, 3], T[i, 4], T[i, 5]))


def loo(A, b, nonneg=False):
    def fit(A, b):
        return nnls(A, b)[0] if nonneg else np.linalg.lstsq(A, b, rcond=None)[0]
    c = fit(A, b); e = []
    for i in range(len(b)):
        k = np.arange(len(b)) != i
        e.append(b[i] - A[i] @ fit(A[k], b[k]))
    return c, (b - A @ c).std(), np.sqrt(np.mean(np.square(e)))


one = np.ones_like(r)
models = [
    ('reach: a + b r (straight line)', np.c_[one, r], False),
    ('reach: k r^2 (curve through zero)', np.c_[r ** 2], False),
    ('reach: k r (fixed tilt about the base axis)', np.c_[r], False),
    ('reach: a + b r + c r^2', np.c_[one, r, r ** 2], False),
    ('forward distance only: a + b x', np.c_[one, x], False),
    ('reach and side: a + b r + c y', np.c_[one, r, y], False),
    ('compliance, shoulder lift: c tau_sl Jz_sl', np.c_[t_sl * Jz_sl], True),
    ('compliance, lift + elbow', np.c_[t_sl * Jz_sl, t_el * Jz_el], True),
    ('compliance, base tilt: c M r', np.c_[F[:, 8] * r], True),
    ('fixed errors: lift + elbow angle', np.c_[Jz_sl, Jz_el], False),
    ('fixed errors: height + lift angle', np.c_[one, Jz_sl], False),
]
print('\n%-46s %-28s resid sd  leave-one-out rms (mm)' % ('model', 'coefficients'))
fits = {}
for name, A, nn in models:
    c, sd, l = loo(A, dz, nn); fits[name] = (c, sd)
    print('%-46s %-28s %5.2f     %5.2f' % (name, np.array2string(c, precision=3, suppress_small=True), sd, l))
k, c0 = np.polyfit(r, dz, 1); res = dz - (c0 + k * r)
print('\nresidual from the straight line by side: ' + '; '.join('y = %.2f: %+.1f mm (n %d)' % (yy, res[y == yy].mean(), (y == yy).sum()) for yy in sorted(set(y))))

if args.plot:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
    series = [(0.0, '#257de0', 'straight ahead (y = 0)'), (0.12, '#f47230', 'y = +0.12 m'), (0.20, '#00b894', 'y = +0.20 m')]
    plt.rcParams.update({'font.size': 11, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(14.5, 6.6), dpi=160, facecolor=SURF)
    fig.text(0.04, 0.945, 'The real jaw tip stands lower than the joint readings say, and more so further out', fontsize=15, fontweight='bold')
    fig.text(0.04, 0.905, 'Height of the model\'s jaw tip above the mat at the moment the real tip touches the mat (mm). 14 table touches, 8 Dec. '
             'Only the side away from the bowl (+y) was measured.', fontsize=10.5, color=INK2)

    ax = fig.add_axes([0.0, 0.07, 0.56, 0.83], projection='3d', facecolor=SURF)
    zr = 30.0
    ax.set_xlim(0, 0.40); ax.set_ylim(-0.05, 0.25); ax.set_zlim(0, zr)
    ax.set_box_aspect((4, 3, 2.4))          # 0.40 m : 0.30 m : 30 mm drawn as 4 : 3 : 2.4, so height is 8 times exaggerated
    rr, aa = np.meshgrid(np.linspace(-c0 / k, 0.37, 9), np.linspace(0, np.radians(50), 9))
    ax.plot_wireframe(rr * np.cos(aa), rr * np.sin(aa), c0 + k * rr, color='#c4c4c4', linewidth=0.7)
    for yy, col, lab in series:
        s = y == yy
        for xi, yi, zi in zip(x[s], y[s], dz[s]):
            ax.plot([xi, xi], [yi, yi], [0, zi], color=col, linewidth=1.6, solid_capstyle='round')
            ax.plot([xi], [yi], [0], marker='o', markersize=3, color=col, alpha=0.45)
        ax.plot(x[s], y[s], dz[s], linestyle='none', marker='o', markersize=9, markerfacecolor=col, markeredgecolor=SURF, markeredgewidth=1.6, label=lab)
    ax.plot([0], [0], [0], marker='s', markersize=8, color=INK)
    ax.text(0.0, 0.0, 2.2, 'arm base', color=INK2, fontsize=9.5, ha='center')
    for i in (int(np.argmin(dz)), int(np.argmax(dz))):
        ax.text(x[i], y[i] - 0.035, dz[i] + 0.6, '%.0f mm' % dz[i], color=INK, fontsize=10.5, ha='center', fontweight='bold')
    ax.set_xlabel('forward from the base, x (m)', labelpad=8); ax.set_ylabel('sideways, y (m)', labelpad=8)
    ax.set_zlabel('height difference (mm)', labelpad=4)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_yticks([0, 0.1, 0.2]); ax.set_zticks([0, 10, 20, 30])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor(SURF); a.pane.set_edgecolor(GRID); a._axinfo['grid'].update(color=GRID, linewidth=0.8)
    ax.view_init(elev=22, azim=-50)
    ax.legend(loc='upper left', bbox_to_anchor=(0.08, 0.95), frameon=False, fontsize=10, handletextpad=0.3)
    fig.text(0.04, 0.035, 'Grey mesh: the straight-line fit in reach, drawn over the measured sector.  Height is drawn 8 times exaggerated.', fontsize=9.5, color=INK2)

    ax2 = fig.add_axes([0.61, 0.14, 0.35, 0.66], facecolor=SURF)
    g = np.linspace(0.15, 0.38, 100)
    ax2.plot(g, c0 + k * g, color='#8a8a8a', linewidth=2, solid_capstyle='round')
    kq = fits['reach: k r^2 (curve through zero)'][0][0]
    ax2.plot(g, kq * g ** 2, color='#c4c4c4', linewidth=2, solid_capstyle='round')
    ax2.text(0.381, c0 + k * 0.38 + 0.4, 'straight line', color=INK2, fontsize=9.5, va='bottom', ha='right')
    ax2.text(0.152, kq * 0.15 ** 2 + 2.6, 'curve through zero', color=INK2, fontsize=9.5, va='bottom', ha='left')
    for yy, col, lab in series:
        s = y == yy
        ax2.plot(r[s], dz[s], linestyle='none', marker='o', markersize=9, markerfacecolor=col, markeredgecolor=SURF, markeredgewidth=1.6)
    ax2.set_xlim(0.14, 0.39); ax2.set_ylim(-4, 30); ax2.axhline(0, color='#b0b0b0', linewidth=1)
    ax2.set_xlabel('reach: distance of the tip from the base axis (m)'); ax2.set_ylabel('height difference (mm)')
    ax2.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35]); ax2.set_yticks([0, 10, 20, 30])
    ax2.grid(True, color=GRID, linewidth=0.8); ax2.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(length=0)
    ax2.set_title('The same 14 touches against reach', fontsize=11.5, loc='left', color=INK, pad=10)
    fig.savefig(args.plot, facecolor=SURF)
    print('wrote', args.plot)
