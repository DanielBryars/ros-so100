# Hold the gripper flat under the overhead camera and photograph it at several gripper angles (no load on the jaws).
import sys, os, numpy as np, cv2
from drive import Arm
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
a = Arm("follower"); last = {}
def cb(m):
    last["im"] = np.frombuffer(m.data, np.uint8).reshape(m.height, -1)[:, :m.width * 3].reshape(m.height, m.width, 3).copy(); last["enc"] = m.encoding
a.node.create_subscription(Image, "/overhead_cam/image_raw", cb, qos_profile_sensor_data)
a.enable(True)
home = [0.0, -1.6, 0.2, 1.25, 0.0, 0.3]
rows = []
ok = a.move(home, speed=0.4)
for roll in (-1.6, 1.6):
    pose = [0.0, -0.2, 1.2, -1.0, roll, 0.3]
    if not (ok and a.move(pose, speed=0.4)):
        print("move refused or failed for roll", roll); continue
    for g in (-0.15, 0.0, 0.135, 0.3, 0.5, 0.7):
        q = list(pose); q[5] = g
        for _ in range(45):
            a.send(q); a.spin(1 / 30)
        im = last["im"]; bgr = im if last["enc"] == "bgr8" else cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        name = "jaw_roll%+.1f_g%+.3f.png" % (roll, g); cv2.imwrite(os.path.join(out, name), bgr)
        rows.append([roll, g] + list(a.q)); print(name, "measured", np.round(a.q, 4).tolist(), "load", np.round(a.effort, 3).tolist())
    ok = a.move(home, speed=0.4)
np.save(os.path.join(out, "jaw_states.npy"), np.array(rows))
print("back at home:", ok)
a.node.destroy_node()
