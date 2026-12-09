# Where do the real jaws stop with nothing between them? Steps the gripper command down from 0.3 and prints command, measured, load.
import numpy as np
from drive import Arm
a = Arm("follower"); a.enable(True)
q = np.array(a.q, float)
def hold(g, s):
    for _ in range(int(s * 30)):
        qq = q.copy(); qq[5] = g; a.send(qq); a.spin(1 / 30)
hold(0.3, 1.5)
print("open: cmd 0.300 meas %.3f load %+.3f" % (a.q[5], a.effort[5]))
for g in np.arange(0.2, -0.521, -0.04):
    hold(g, 0.5)
    print("cmd %+.3f meas %+.3f load %+.3f" % (g, a.q[5], a.effort[5]))
hold(0.0, 1.0)
print("back at 0.0: meas %.3f" % a.q[5])
a.node.destroy_node()
