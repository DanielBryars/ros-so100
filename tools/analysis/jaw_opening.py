"""Unloaded jaw opening, real against sim, from overhead photos of the gripper held flat (jaws side by side).

    python tools/analysis/jaw_opening.py outputs/touch_20261208/jaw

The photos and jaw_states.npy come from ~/claude-scratch/jaw_view.py on the desktop (arm at
[0, -0.2, 1.2, -1.0, -1.6, g], gripper stepped through six angles, nothing between the jaws). For each
photo the sim is rendered at the measured joints with the gripper angle varied, and the sim silhouette is
matched to the green pixels of the photo over image shifts (intersection over union). The gripper angle
whose silhouette fits best, minus the measured one, is how much wider (+) the real jaws stand than the
model's at the same reading.
"""
import sys

import cv2
import mujoco
import numpy as np
from scipy.signal import fftconvolve

sys.path.insert(0, 'tools')
from sim_replay import Sim  # noqa: E402

folder = sys.argv[1]
sim = Sim(); m, d = sim.model, sim.data
names = [m.body(i).name for i in range(m.nbody)]
arm = [i for i, n in enumerate(names) if n not in ('world', 'bowl', 'duplo')]
grip = [i for i, n in enumerate(names) if n in ('gripper', 'moving_jaw')]
fp, mp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ('fixed_pad', 'moving_pad')]
st = np.load(folder + '/jaw_states.npy'); st = st[st[:, 0] < 0]      # roll -1.6: the wrist camera is underneath, both jaws in view
fromto = np.zeros(6)


def best_shift(a, b):
    """Largest intersection over union of masks a and b over all shifts of b."""
    inter = fftconvolve(a.astype(np.float32), b[::-1, ::-1].astype(np.float32), mode='full')
    iou = inter / (a.sum() + b.sum() - inter + 1e-6)
    k = np.unravel_index(np.argmax(iou), iou.shape)
    return float(iou[k]), k[1] - (b.shape[1] - 1), k[0] - (b.shape[0] - 1)


print('measured gripper (rad) | best-fitting sim gripper | difference | IoU | shift px | sim pad gap at the measured angle, at the fitted angle (mm)')
for r in st:
    real = cv2.imread(folder + '/jaw_roll%+.1f_g%+.3f.png' % (r[0], r[1]))
    hsv = cv2.cvtColor(real, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 90)
    q = r[2:8].copy(); sim.reset(q, [0.6, 0.3], 0.0)
    seg = sim.bodies('overhead_cam'); ys, xs = np.where(np.isin(seg, grip))
    x0, x1, y0, y1 = xs.min() - 25, xs.max() + 25, ys.min() - 5, ys.max() + 30      # window on the gripper, a little of the wrist
    a = green[y0:y1, x0:x1]
    res = []
    for g in np.arange(q[5] - 0.20, q[5] + 0.301, 0.01):
        qq = q.copy(); qq[5] = g; sim.reset(qq, [0.6, 0.3], 0.0)
        b = np.isin(sim.bodies('overhead_cam'), arm)[y0:y1, x0:x1]
        res.append((best_shift(a, b), g))
    (iou, dx, dy), g = max(res)
    gaps = []
    for gg in (q[5], g):
        qq = q.copy(); qq[5] = gg; sim.reset(qq, [0.6, 0.3], 0.0)
        gaps.append(1000 * mujoco.mj_geomDistance(m, d, fp, mp, 1.0, fromto))
    print('  %+.3f | %+.3f | %+.3f | %.3f | %+d, %+d | %.1f, %.1f' % (q[5], g, g - q[5], iou, dx, dy, gaps[0], gaps[1]))
