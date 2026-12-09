"""Scored closed-loop evaluation of a checkpoint in the sim, against ground truth.

    <venv python> tools/policy_eval_sim.py <trials> [out.csv] [--steps 900] [--home q1,..,q6]

--home: start pose in rad instead of the expert's home, e.g. the leader's folded rest pose
0,-1.6,1.58,1.2,1.6,-0.17 for a policy trained on teleoperated episodes.

Needs the sim running (ros2 launch so100_sim sim.launch.py teleop:=false ) and
the policy node idle (tools/policy.sh sim <checkpoint> -p autostart:=false -p max_steps:=900).
Per trial: arm to the expert's home pose, /sim/reset (block to a random spot and heading),
/policy/start, wait for the policy to go idle, then read /sim/target_truth. Success: the block's
centre is inside the bowl's rim and below its top (z < 0.06 m).
"""
import csv
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
HOME = np.array([0.0, -1.6, 0.2, 1.25, 0.0, 0.5])      # the expert's home pose
BOWL = np.array([0.263, -0.1675])                        # scenes/so100_with_wrist_cam.xml
BOWL_R = 0.075                                          # inside the rim (80 mm)


class Eval(Node):
    def __init__(self):
        super().__init__('policy_eval_sim')
        self.q = None; self.truth = None; self.status = ''
        self.create_subscription(JointState, '/joint_states', self.on_q, 1)
        self.create_subscription(PointStamped, '/sim/target_truth', lambda m: setattr(self, 'truth', np.array([m.point.x, m.point.y, m.point.z])),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/policy/status', lambda m: setattr(self, 'status', m.data), 1)
        self.cmd = self.create_publisher(JointState, '/joint_command', 1)
        self.reset = self.create_client(Trigger, '/sim/reset')
        self.start = self.create_client(Trigger, '/policy/start')

    def on_q(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            self.q = np.array([d[j] for j in JOINTS])

    def spin(self, s):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def call(self, cli):
        if not cli.wait_for_service(timeout_sec=20.0):
            raise SystemExit('service %s not available' % cli.srv_name)
        f = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, f, timeout_sec=10.0)

    def go_home(self):
        t = time.time()
        while time.time() - t < 15.0:
            m = JointState(); m.header.stamp = self.get_clock().now().to_msg(); m.name = JOINTS; m.position = [float(v) for v in HOME]
            self.cmd.publish(m)
            self.spin(0.1)
            if self.q is not None and np.abs(self.q - HOME).max() < 0.03:
                return True
        return False


def main():
    n = int(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else None
    steps = int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv else 900
    if '--home' in sys.argv:
        HOME[:] = [float(v) for v in sys.argv[sys.argv.index('--home') + 1].split(',')]
    rclpy.init(); e = Eval(); rows = []
    e.spin(2.0)
    for t in range(1, n + 1):
        home = e.go_home()
        e.call(e.reset); e.spin(1.5)
        b0 = e.truth.copy()
        e.call(e.start); e.spin(2.0)
        t0 = time.time()
        while time.time() - t0 < steps / 30.0 + 30.0 and not e.status.startswith('idle'):
            e.spin(0.2)
        timed_out = not e.status.startswith('idle')
        e.spin(1.0)
        b1 = e.truth.copy()
        ok = int(bool(np.linalg.norm(b1[:2] - BOWL) < BOWL_R and b1[2] < 0.06))
        moved = float(np.linalg.norm(b1[:2] - b0[:2]))
        rows.append([t, round(b0[0], 3), round(b0[1], 3), round(b1[0], 3), round(b1[1], 3), round(b1[2], 3), round(moved, 3), int(home), int(timed_out), ok])
        print('trial %d: block %.3f,%.3f -> %.3f,%.3f z %.3f  moved %.3f  %s%s%s' % (t, b0[0], b0[1], b1[0], b1[1], b1[2], moved,
              'SUCCESS' if ok else 'FAIL', '' if home else ' (did not reach home)', ' (policy did not finish)' if timed_out else ''), flush=True)
    print('successes: %d of %d' % (sum(r[-1] for r in rows), len(rows)))
    if out:
        with open(out, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['trial', 'x0', 'y0', 'x1', 'y1', 'z1', 'moved', 'reached_home', 'timed_out', 'success']); w.writerows(rows)
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
