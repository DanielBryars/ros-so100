#!/usr/bin/env python3
"""Re-zero an arm's calibration from the servo counts read in the v3 zero jig.

The jig (so100-calibration-jigs/README.md, "Jig v3") holds the arm at the model's zero pose:
every joint of so101_new_calib.urdf at 0 rad, gripper excepted. The driver maps counts to
radians linearly over [range_min, range_max] -> [lower, upper], so the count read in the jig
has to land on 0 rad: this shifts range_min and range_max of each joint by the same amount.
The slope (counts per radian) and the gripper are left alone.

    python3 tools/calibration/jig_zero.py leader --counts 2015,1278,2216,2749,4076,2050
    python3 tools/calibration/jig_zero.py leader --topic            # average /leader/joint_counts (needs ROS)
    python3 tools/calibration/jig_zero.py leader --counts ... --write   # rewrite leader_so100.json

Without --write nothing is changed; the table shows what would be. A shifted range may run
past 4095 (or below 0): that is fine, the driver wraps counts modulo 4096 relative to
range_min since 24 Nov 2026, and keeping range_max > range_min keeps the span readable.
"""
import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(REPO, 'ros2_ws', 'src', 'so100_telemetry', 'config')
URDF = os.path.join(REPO, 'ros2_ws', 'src', 'so101_description', 'urdf', 'so101_new_calib.urdf')
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
ZEROED = JOINTS[:5]          # the jig does not constrain the gripper
TURN = 4096
DEG = 360.0 / TURN           # degrees per count


def urdf_limits(path):
    limits = {}
    for joint in ET.parse(path).getroot().findall('joint'):
        limit = joint.find('limit')
        if limit is not None:
            limits[joint.get('name')] = (float(limit.get('lower')), float(limit.get('upper')))
    return limits


def zero_count(cal, lower, upper):
    """The count that reads 0 rad under a calibration entry."""
    return cal['range_min'] + (0.0 - lower) / (upper - lower) * (cal['range_max'] - cal['range_min'])


def wrap_half(delta):
    """Bring a count difference into (-2048, 2048]."""
    return (delta + TURN / 2) % TURN - TURN / 2 if delta != TURN / 2 else delta


def read_topic(arm, seconds):
    import rclpy
    from std_msgs.msg import Int32MultiArray
    rclpy.init()
    node = rclpy.create_node('jig_zero_reader')
    samples = []
    node.create_subscription(Int32MultiArray, '/%s/joint_counts' % arm,
                             lambda m: samples.append(list(m.data)), 10)
    deadline = node.get_clock().now().nanoseconds + int(seconds * 1e9)
    while node.get_clock().now().nanoseconds < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    samples = [s for s in samples if len(s) == len(JOINTS) and -1 not in s]
    if not samples:
        sys.exit('no complete readings on /%s/joint_counts in %.1f s' % (arm, seconds))
    spread = [max(s[i] for s in samples) - min(s[i] for s in samples) for i in range(len(JOINTS))]
    mean = [sum(s[i] for s in samples) / len(samples) for i in range(len(JOINTS))]
    print('%d samples; spread per joint (counts): %s' % (len(samples), spread))
    if max(spread) > 4:
        print('WARNING: counts moved while sampling; is the arm seated and torque off?')
    return mean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('arm', choices=['leader', 'follower'])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--counts', help='six comma-separated counts in bus order (pan, lift, elbow, flex, roll, gripper)')
    src.add_argument('--topic', action='store_true', help='average /<arm>/joint_counts for --seconds')
    ap.add_argument('--seconds', type=float, default=2.0)
    ap.add_argument('--calibration', default=None, help='calibration JSON (default: config/<arm>_so100.json)')
    ap.add_argument('--urdf', default=URDF)
    ap.add_argument('--write', action='store_true', help='rewrite the calibration file in place')
    a = ap.parse_args()

    path = a.calibration or os.path.join(CONFIG, '%s_so100.json' % a.arm)
    with open(path) as f:
        cal = json.load(f)
    limits = urdf_limits(a.urdf)
    counts = [float(c) for c in a.counts.split(',')] if a.counts else read_topic(a.arm, a.seconds)
    if len(counts) != len(JOINTS):
        sys.exit('need %d counts, got %d' % (len(JOINTS), len(counts)))

    print('%-14s %8s %9s %8s %9s %10s   %s' % ('joint', 'jig', 'old zero', 'shift', 'shift', 'was', 'range old -> new'))
    print('%-14s %8s %9s %8s %9s %10s' % ('', 'count', 'count', 'counts', 'deg', 'deg'))
    new = json.loads(json.dumps(cal))
    for name, c in zip(JOINTS, counts):
        entry = cal[name]
        lower, upper = limits[name]
        span = entry['range_max'] - entry['range_min']
        if name not in ZEROED:
            # Report only: the model gripper zero is slightly open, the jig leaves it free.
            was = math.degrees(lower + (c - entry['range_min']) / span * (upper - lower))
            print('%-14s %8.0f %9s %8s %9s %10.2f   %d-%d (unchanged; read with the jaws closed?)'
                  % (name, c, '-', '-', '-', was, entry['range_min'], entry['range_max']))
            continue
        z = zero_count(entry, lower, upper)
        shift = int(round(wrap_half(c - z)))
        was = shift * DEG                    # the angle the old calibration gave the jig pose
        new[name]['range_min'] = entry['range_min'] + shift
        new[name]['range_max'] = entry['range_max'] + shift
        flag = ''
        if abs(shift) > 1000:
            flag = '  <-- %.0f deg: half a turn? check the gripper is seated the right way up' % was
        print('%-14s %8.0f %9.1f %+8d %+9.2f %+10.2f   %d-%d -> %d-%d%s'
              % (name, c, z, shift, shift * DEG, was, entry['range_min'], entry['range_max'],
                 new[name]['range_min'], new[name]['range_max'], flag))
    outside = [n for n in ZEROED if not 0 <= new[n]['range_min'] <= new[n]['range_max'] <= TURN - 1]
    if outside:
        print('range leaves 0..4095 for %s: needs the driver\'s modulo-4096 wrap (in since 24 Nov 2026).' % ', '.join(outside))
    if a.write:
        with open(path, 'w') as f:
            json.dump(new, f, indent=4)
            f.write('\n')
        print('wrote', path)
    else:
        print('dry run; add --write to update', path)


if __name__ == '__main__':
    main()
