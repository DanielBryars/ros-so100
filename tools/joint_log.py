#!/usr/bin/env python3
"""Write an arm's joint readings and the commands sent to it to a csv until interrupted (Ctrl-C or SIGTERM):
where the arm was, tick by tick, during a policy trial.

  tools/joint_log.py trial_joints.csv [--state /follower/joint_states] [--command /follower/joint_command]

One row per message: seconds since the first one, 'state' or 'cmd', the six positions (rad) and, for a
state, the six efforts (fraction of full torque). The columns are in the order of the first state message."""
import argparse, signal, time
import rclpy
from sensor_msgs.msg import JointState


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--state', default='/follower/joint_states')
    ap.add_argument('--command', default='/follower/joint_command')
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node('joint_log')
    f = open(a.out, 'w')
    names, t0, n = [], [None], [0]

    def row(kind, m):
        if not names:
            if kind != 'state':
                return
            names.extend(m.name)
            f.write('t,kind,' + ','.join(names) + ',' + ','.join('effort_' + k for k in names) + '\n')
        now = time.time()
        if t0[0] is None:
            t0[0] = now
        pos = dict(zip(m.name, m.position)) if m.name else dict(zip(names, m.position))
        eff = dict(zip(m.name, m.effort)) if len(m.effort) == len(m.name) else {}
        f.write('%.3f,%s,%s,%s\n' % (now - t0[0], kind, ','.join('%.4f' % pos[k] if k in pos else '' for k in names),
                                     ','.join('%.3f' % eff[k] if k in eff else '' for k in names)))
        n[0] += 1

    node.create_subscription(JointState, a.state, lambda m: row('state', m), 50)
    node.create_subscription(JointState, a.command, lambda m: row('cmd', m), 50)
    stop = [False]
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.__setitem__(0, True))
    while not stop[0]:
        try:
            rclpy.spin_once(node, timeout_sec=0.05)
        except Exception:
            break
    f.close()
    print('%d rows -> %s' % (n[0], a.out))


if __name__ == '__main__':
    main()
