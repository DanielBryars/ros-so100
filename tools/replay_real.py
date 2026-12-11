#!/usr/bin/env python3
"""Send the commands of a recorded episode to the follower again, tick by tick: what does the arm do
today with the commands of a demonstration?

  tools/replay_real.py actions.npy [--rate 30] [--state /follower/joint_states]
      [--command /follower/joint_command] [--enable /follower/enable] [--start-tol 0.4] [--hold 1.5]

actions.npy: N x 6 commands in rad, joints in the order shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll, gripper (the dataset's `action` column, one row per 30 Hz frame).

The arm has to be near the first command (the demonstrations start at the leader's rest pose, which is
where the teleop relay leaves the follower); otherwise nothing is sent. The first 30 ticks blend from
the reading to the commands, as the policy node does; after that the commands go out as recorded, with
no rate limit of this tool's own (the driver's is the one they met on the day). After the last command
it is held for --hold seconds and the tool ends. The line "replay finished after N ticks" is the one
tools/policy_eval_places.sh waits for (checkpoint given as replay:<directory with p<place>.npy>).
"""
import argparse, sys, time
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('actions')
    ap.add_argument('--rate', type=float, default=30.0)
    ap.add_argument('--state', default='/follower/joint_states')
    ap.add_argument('--command', default='/follower/joint_command')
    ap.add_argument('--enable', default='/follower/enable', help="SetBool service switched on before the first command ('' for none)")
    ap.add_argument('--start-tol', type=float, default=0.4, help='rad: how far any arm joint may read from the first command')
    ap.add_argument('--ramp', type=int, default=30, help='ticks over which the reading is blended into the commands')
    ap.add_argument('--hold', type=float, default=1.5, help='seconds the last command is held')
    ap.add_argument('--dry-run', action='store_true', help='check the file and the start pose, send nothing')
    a = ap.parse_args()

    A = np.load(a.actions).astype(np.float64)
    if A.ndim != 2 or A.shape[1] != 6 or len(A) < 2 or not np.isfinite(A).all():
        sys.exit('%s: expected N x 6 finite commands, got %s' % (a.actions, A.shape))
    step = np.abs(np.diff(A, axis=0)).max()
    if step > 0.35:
        sys.exit('%s: a step of %.2f rad between two ticks: not a %g Hz record of an arm' % (a.actions, step, a.rate))

    rclpy.init()
    node = rclpy.create_node('replay_real')
    st = {'q': None, 't': 0.0}

    def on_state(m):
        d = dict(zip(m.name, m.position))
        if all(n in d and np.isfinite(d[n]) for n in JOINTS):
            st['q'] = np.array([d[n] for n in JOINTS]); st['t'] = time.time()

    node.create_subscription(JointState, a.state, on_state, 10)
    pub = node.create_publisher(JointState, a.command, 10)

    def say(s):
        print('[replay] ' + s, flush=True)

    end = time.time() + 5.0
    while st['q'] is None and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if st['q'] is None:
        sys.exit('no joint readings on %s' % a.state)
    off = np.abs(st['q'][:5] - A[0, :5])
    say('%d commands (%.1f s) from %s; arm reads %s, first command %s' % (len(A), len(A) / a.rate, a.actions, np.round(st['q'], 3), np.round(A[0], 3)))
    if off.max() > a.start_tol:
        sys.exit('the arm is %.2f rad from the first command in %s: not started' % (off.max(), JOINTS[int(off.argmax())]))
    if a.dry_run:
        say('dry run: nothing sent'); return
    if a.enable:
        cli = node.create_client(SetBool, a.enable)
        if cli.wait_for_service(timeout_sec=5.0):
            cli.call_async(SetBool.Request(data=True))
        else:
            say('enable service %s not available' % a.enable)

    def send(q):
        m = JointState()
        m.header.stamp = node.get_clock().now().to_msg()
        m.name = list(JOINTS)
        m.position = [float(v) for v in q]
        pub.publish(m)

    q0 = st['q'].copy()
    t_next = time.time()
    last = A[0]
    for k in range(len(A)):
        if time.time() - st['t'] > 1.0:
            say('no fresh joint readings for %.1f s: stopped at tick %d, holding' % (time.time() - st['t'], k))
            break
        last = q0 + (k + 1) / a.ramp * (A[k] - q0) if k < a.ramp else A[k]
        send(last)
        if k == 0 or (k + 1) % int(5 * a.rate) == 0:
            say('step %d: state %s  cmd %s' % (k + 1, np.round(st['q'], 3), np.round(last, 3)))
        t_next += 1.0 / a.rate
        while True:
            left = t_next - time.time()
            rclpy.spin_once(node, timeout_sec=max(0.0, min(0.01, left)))
            if left <= 0:
                break
    say('replay finished after %d ticks; holding the last command for %.1f s' % (k + 1, a.hold))
    end = time.time() + a.hold
    while time.time() < end:
        send(last)
        rclpy.spin_once(node, timeout_sec=1.0 / a.rate)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
