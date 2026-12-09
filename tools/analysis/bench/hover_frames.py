"""Overhead frames of the follower hovering (no contact) at several reaches, to see whether the base moves
in the image when the arm reaches out (tools/analysis/frame_shift.py measures it).

    python hover_frames.py <out dir> [hover height of the model tip, default 0.06 m]

Run on the desktop with the drivers and the overhead camera up, beside drive.py (the scratch helper that
checks every move in MuJoCo first). Goes 0.18, 0.34, 0.18, 0.26, 0.34, 0.22, 0.30, 0.18, 0.34, 0.18 m
straight ahead, gripper 10 deg from vertical and open, 1.5 s settled at each, and saves the mean of 8
frames per pose with the measured joints and loads (poses.json). Leaves the arm at home, holding.
"""
import os, sys, json
import numpy as np, cv2
from drive import Arm, ik, NAMES

out = sys.argv[1]; z = float(sys.argv[2]) if len(sys.argv) > 2 else 0.06
os.makedirs(out, exist_ok=True)
a = Arm('follower'); a.enable(True)
HOME = [0.0, -1.6, 0.2, 1.25, 0.0, 0.7]
assert a.move(HOME, speed=0.5, floor=0.02, settle=0.3)
rows = []
seq = [0.18, 0.34, 0.18, 0.26, 0.34, 0.22, 0.30, 0.18, 0.34, 0.18]
for k, x in enumerate(seq):
    q, err = ik(a.sim, np.array([x, 0.0, z]), 10.0, 0.0, 0.7)
    if err > 0.002:
        print('unreachable', x); continue
    if not a.move(q, speed=0.4, floor=0.02, settle=1.5):
        print('refused', x); continue
    fr = np.mean([a.frame().astype(np.float32) for _ in range(8)], axis=0)
    name = '%02d_x%02.0f.png' % (k, x * 100)
    cv2.imwrite(os.path.join(out, name), cv2.cvtColor(fr.round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    a.spin(0.05)
    rows.append(dict(name=name, x=x, cmd=[float(v) for v in q], meas=[float(v) for v in a.q], load=[float(v) for v in a.effort]))
    print(name, 'meas', np.round(a.q, 3), 'load', np.round(a.effort, 3), flush=True)
json.dump(rows, open(os.path.join(out, 'poses.json'), 'w'), indent=1)
a.move(HOME, speed=0.5, floor=0.02, settle=0.3)
a.node.destroy_node()
