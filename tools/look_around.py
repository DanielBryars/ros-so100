#!/usr/bin/env python3
"""Find the block when the overhead camera no longer sees it (10 Dec 2026: a policy lost it from its
jaws and it came to rest 0.35 m past the bowl, off the overhead picture). Pans the wrist camera around the bench from 0.3 m up, puts every pale
block-sized blob on the table plane and reports the places seen from several pan angles.

  tools/look_around.py <out dir> [--pans=-1.6,-1.2,...] [--speed 0.5]
  tools/look_around.py --home          # no looking: open the gripper where it is and go to the home pose

Needs the follower's driver and the wrist camera running and nothing else commanding the follower. Every
pose is checked in the arm model first. The follower ends at the expert's home pose, holding (torque on).
Prints one line per place, the most often seen first:
  seen 4 times at (0.530, -0.320), 0.59 m from the base: OUT OF REACH
and saves the pictures (pano_<pan>.png) and a sheet of them (sheet.png) in <out dir>."""
import argparse, os, sys, time
import numpy as np
import cv2
import mujoco
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, Image, CameraInfo
from std_srvs.srv import SetBool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'ros2_ws', 'src', 'so100_expert'))
from so100_expert.kinematics import Kinematics, JOINTS, PAN_AXIS_X, interpolate, self_tol_on_path   # noqa: E402

HOME = [0.0, -1.6, 0.2, 1.25, 0.0, -0.15]
LOOK = [-1.0, 0.6, 0.4, 1.57]     # lift, elbow, wrist flex, wrist roll: camera 0.29 m up, 0.2 m out, looking 42 deg down and outward
BLOCK_LONG = (0.035, 0.11)        # a blob whose long side on the table plane is in this range (m) may be the 64 mm block
OPEN_WIDE = 0.95                  # rad: as wide as the policies and the demonstrations open the jaws (0.94 read on the arm)
REACH = 0.375                     # the model's jaw tip reaches the table this far from the pan axis at the expert's 10 deg pitch (0.43 m at 60 deg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?')
    ap.add_argument('--home', action='store_true', help='only open the gripper where it is and go to the home pose, so that the overhead camera sees the whole mat and nothing stays in the jaws')
    ap.add_argument('--pans', default='-1.6,-1.2,-0.8,-0.4,0,0.4,0.8,1.2,1.6')
    ap.add_argument('--speed', type=float, default=0.5, help='joint speed, rad/s')
    ap.add_argument('--arm', default='follower')
    a = ap.parse_args()
    pans = [float(v) for v in a.pans.split(',')]
    if not a.home:
        if not a.out:
            ap.error('an output directory is needed')
        os.makedirs(a.out, exist_ok=True)
    kin = Kinematics(os.path.join(REPO, 'scenes', 'so100_with_wrist_cam.xml'))
    cam = mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_CAMERA, 'wrist_cam')

    rclpy.init()
    node = rclpy.create_node('look_around')
    st = {'q': None, 'img': None, 'K': None}

    def on_state(m):
        q = dict(zip(m.name, m.position))
        if all(n in q and np.isfinite(q[n]) for n in JOINTS):
            st['q'] = np.array([q[n] for n in JOINTS])
    node.create_subscription(JointState, '/%s/joint_states' % a.arm, on_state, 1)
    node.create_subscription(Image, '/wrist_cam/image_raw', lambda m: st.__setitem__('img', (np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3), time.time())), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/wrist_cam/camera_info', lambda m: st.__setitem__('K', np.array(m.k, float).reshape(3, 3)), 1)
    pub = node.create_publisher(JointState, '/%s/joint_command' % a.arm, 1)
    cli = node.create_client(SetBool, '/%s/enable' % a.arm)

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.01)

    def send(q):
        m = JointState()
        m.header.stamp = node.get_clock().now().to_msg()
        m.name = list(JOINTS)
        m.position = [float(v) for v in q]
        pub.publish(m)

    def move(target, floor):
        target = np.array(target, float)
        path = interpolate(st['q'], target, a.speed / 30.0)
        kin.set(st['q'])
        z0 = kin.zmin()      # leaving a low pose (parked): the floor rises with the path
        d0 = kin.self_depth()      # leaving a pose pressed into the rest: the allowance shrinks with the path
        for k, q in enumerate(path):
            why = kin.check(q, floor if z0 >= floor else z0 + (floor - z0) * (k + 1) / len(path) - 0.004, self_tol_on_path(d0, k, len(path)))
            if why:
                raise SystemExit('pose refused (%s) on the way to %s' % (why, np.round(target, 2)))
        for q in path:
            send(q)
            spin(1 / 30)
        end = time.time() + 3.0
        while time.time() < end and np.abs(st['q'][:5] - target[:5]).max() > 0.02:
            send(target)
            spin(1 / 30)
        for _ in range(15):
            send(target)
            spin(1 / 30)

    t0 = time.time()
    while st['q'] is None or st['img'] is None:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - t0 > 8:
            raise SystemExit('no joint states or no wrist picture: are the driver and the cameras running?')
    spin(0.5)
    K = st['K']
    if K is None:      # no camera_info: the scene's own camera
        f = 240 / np.tan(np.radians(kin.m.cam_fovy[cam]) / 2)
        K = np.array([[f, 0, 320.0], [0, f, 240.0], [0, 0, 1.0]])
    if not cli.wait_for_service(timeout_sec=3.0):
        raise SystemExit('no enable service for the ' + a.arm)
    fut = cli.call_async(SetBool.Request(data=True))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=3)
    send(st['q'])
    if a.home:
        held = float(st['q'][5])
        # Let go of whatever is in the jaws before moving: carried home it would be out of sight. Wide open, not
        # the 0.5 rad of the home pose: jaws shut on the block's 64 mm length stand at 0.50 rad, and opened to 0.5
        # they kept it (11 Dec: carried home, then flung out of reach by the next moves)
        for _ in range(36):
            send([*st['q'][:5], OPEN_WIDE])
            spin(1 / 30)
        move([*HOME[:5], 0.5], 0.025)
        what = ' (something was in the jaws)' if 0.03 < held < 0.35 else ' (open, or shut on the length of the block)' if 0.42 < held < 0.58 else ''
        print('gripper read %.3f rad before opening%s; follower holding at home, gripper open' % (held, what))
        node.destroy_node()
        rclpy.shutdown()
        return
    move(HOME, 0.025)
    move([0.0, *LOOK, HOME[5]], 0.06)

    found, shots = [], []
    for pan in pans:
        move([pan, *LOOK, HOME[5]], 0.06)
        t = time.time()
        spin(0.8)
        while st['img'][1] < t + 0.6:
            spin(0.05)
        img = cv2.cvtColor(st['img'][0], cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(a.out, 'pano_%+.1f.png' % pan), img)
        kin.set(st['q'])
        c = kin.d.cam_xpos[cam].copy()
        R = kin.d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
        mask = cv2.morphologyEx(((grey > 75) & (sat < 110)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, cen = cv2.connectedComponentsWithStats(mask)
        show = cv2.convertScaleAbs(img, alpha=2.2, beta=10)
        for i in range(1, n):
            if not (40 <= stats[i, 4] <= 6000):
                continue
            ray = R @ np.linalg.solve(K, [cen[i][0], cen[i][1], 1.0])
            if ray[2] > -0.05:      # at or above the horizon: not on the table
                continue
            p = c + (0.012 - c[2]) / ray[2] * ray
            dist = float(np.linalg.norm(p - c))
            long_side = max(stats[i, 2], stats[i, 3]) * dist / K[0, 0]
            if BLOCK_LONG[0] < long_side < BLOCK_LONG[1] and dist < 1.2:
                found.append((pan, float(p[0]), float(p[1])))
                cv2.circle(show, (int(cen[i][0]), int(cen[i][1])), 30, (0, 255, 255), 2)
                cv2.putText(show, '%.2f, %.2f' % (p[0], p[1]), (int(cen[i][0]) + 34, int(cen[i][1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(show, 'pan %+.1f' % pan, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        shots.append(cv2.resize(show, (480, 360)))
    while len(shots) % 3:
        shots.append(np.zeros_like(shots[0]))
    cv2.imwrite(os.path.join(a.out, 'sheet.png'), np.vstack([np.hstack(shots[i:i + 3]) for i in range(0, len(shots), 3)]))
    move([0.0, *LOOK, HOME[5]], 0.06)
    move(HOME, 0.025)

    # the same thing on the table is seen from neighbouring pans at nearly the same place; anything
    # standing above the table is not, since its place on the table plane moves with the camera
    groups = []
    for pan, x, y in found:
        for g in groups:
            if np.hypot(x - np.mean(g['x']), y - np.mean(g['y'])) < 0.05 and pan not in g['pans']:
                g['x'].append(x); g['y'].append(y); g['pans'].append(pan)
                break
        else:
            groups.append({'x': [x], 'y': [y], 'pans': [pan]})
    groups.sort(key=lambda g: -len(g['pans']))
    for g in groups:
        x, y = float(np.mean(g['x'])), float(np.mean(g['y']))
        d = float(np.hypot(x - PAN_AXIS_X, y))
        print('seen %d time%s at (%.3f, %.3f), %.2f m from the base: %s' % (
            len(g['pans']), '' if len(g['pans']) == 1 else 's', x, y, d, 'within reach' if d <= REACH else 'OUT OF REACH'), flush=True)
    if not groups:
        print('nothing block-sized seen on the table')
    print('follower holding at home; pictures in ' + a.out)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
