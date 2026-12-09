"""Model-versus-real jaw height at table contact, from the expert's touch tests.

    tools/expert.sh real -p "touch_test:=[x, y]" -p descent_step:=0.002 > log      (one per point)
    python tools/analysis/touch_droop.py "outputs/touch_20261208/fine/*.log"

The trace in each log lists, every descent step, the commanded tip z, the tip z that forward kinematics
gives for the measured joints, and the loads on shoulder lift, elbow flex and wrist flex. Contact is
taken from the elbow load: in free descent it stays level (the shoulder load does not: it falls steadily
as the arm reaches down, and the measured height closes on the commanded one with it, so neither marks
the touch), and from the touch on it falls. The tip height from the measured joints at that sample is how
far above the table the model puts the jaw tip when the real one touches it.
"""
import glob
import os
import re
import sys

import numpy as np

rows = []
for f in sorted(sum([glob.glob(a) for a in sys.argv[1:]], [])):
    txt = open(f, encoding='utf-8', errors='replace').read()
    m = re.search(r'touch test at \(([-\d.]+), ([-\d.]+)\)', txt)
    tr = np.array([[float(v) for v in re.findall(r'[-+]\d+\.\d+', ln)] for ln in txt.splitlines() if re.match(r'^\s+[-+]\d\.\d{3} [-+]\d\.\d{3} \|', ln)])
    if m is None or len(tr) < 25:
        print('%-20s no usable trace (%s)' % (os.path.basename(f), 'hover pose unreachable' if 'unreachable' in txt else 'needs descent_step 0.002')); continue
    x, y = float(m.group(1)), float(m.group(2))
    el = tr[:, 3]; sm = np.convolve(el, np.ones(3) / 3, mode='same')      # 3-sample mean: the reading dithers by 0.01
    on = None
    for i in range(20, len(tr) - 2):
        base = np.median(sm[i - 18:i - 5])
        if sm[i] < base - 0.010 and sm[i + 1] < base - 0.010 and el[i + 2] < base - 0.006:
            on = i; break
    if on is None:
        print('%-20s no fall of the elbow load found' % os.path.basename(f)); continue
    while on > 10 and sm[on - 1] < base - 0.004:      # back to where it first left the level
        on -= 1
    early = slice(8, 20)
    rows.append((np.hypot(x, y), 1000 * tr[on, 1]))
    print('%-20s x %.2f y %+.2f reach %.3f  touch at model tip z %+5.1f mm (commanded %+5.1f)   in free descent the measured tip is %+.1f mm from the commanded, shoulder-lift load %.3f' % (
        os.path.basename(f), x, y, rows[-1][0], rows[-1][1], 1000 * tr[on, 0], 1000 * np.median((tr[:, 1] - tr[:, 0])[early]), np.median(tr[early, 2])))
r = np.array(rows)
if len(r) > 3:
    k, c0 = np.polyfit(r[:, 0], r[:, 1], 1); res = r[:, 1] - (c0 + k * r[:, 0])
    print('\nstraight line in reach (distance of the tip from the base axis): model tip height at the real touch = %.1f mm %+.1f mm per 0.1 m' % (c0, k / 10))
    print('  zero at reach %.3f m; %.1f mm at 0.18 m, %.1f mm at 0.34 m; residual sd %.1f mm, n %d' % (-c0 / k, c0 + k * 0.18, c0 + k * 0.34, res.std(), len(r)))
