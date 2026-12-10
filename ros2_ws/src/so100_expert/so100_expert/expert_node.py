#!/usr/bin/env python3
"""Scripted pick-and-place expert: sees the Duplo with the overhead camera, picks it up and drops
it in the bowl, and (optionally) drives the recorder so every success becomes a dataset episode.

    tools/expert.sh real                       # one episode, no recording
    tools/expert.sh real --episodes 20 --record  # with the recorder running (tools/record.sh real ...)
    tools/expert.sh sim --record

It speaks the same topic contract as the recorder and the policy node, so it drives the real
follower or the MuJoCo backend alike. Every joint-space move is checked in the model first
(nothing below the floor, no self-collision); the descent onto the block stops early if the arm
reports it has touched something; a grasp that closed on air is reported as a failure; the
overhead image after the drop decides success. The block's base-frame position is published on
/target_point before each episode, which is the coordinate vACT+ conditions on.

Between episodes it waits for a block to appear on the table outside the bowl, so a person can
just keep putting it back.
"""
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import SetBool, Trigger
from std_msgs.msg import Float64

from so100_expert.kinematics import (JOINTS, JAW_TIP, GRIPPER_CLOSED, Kinematics, interpolate, self_tol_on_path)
from so100_expert.perception import (Camera, Perception, WristCamera, scene_camera_matrix, DUPLO_LENGTH, DUPLO_WIDTH, DUPLO_HEIGHT, DUPLO_STUD)

ROLL_MAX = 2.7           # wrist_roll range in the model is +-2.79
LOAD_JOINTS = [1, 2, 3]   # shoulder_lift, elbow_flex, wrist_flex: the joints a vertical touch loads

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))


class Failure(Exception):
    pass


class Expert(Node):
    def __init__(self):
        super().__init__('expert')
        p = self.declare_parameter
        try:
            from ament_index_python.packages import get_package_share_directory
            default_ext = os.path.join(get_package_share_directory('so100_telemetry'), 'config', 'overhead_cam_extrinsics.yaml')
        except Exception:
            default_ext = ''
        self.scene = p('scene', os.path.join(REPO_ROOT, 'scenes', 'so100_with_wrist_cam.xml')).value
        self.extrinsics = p('extrinsics', default_ext).value
        self.camera_info = p('camera_info', '').value
        self.wrist_info = p('wrist_info', os.path.join(os.path.dirname(default_ext), 'wrist_cam.yaml') if default_ext else '').value
        self.wrist_topic = p('wrist_topic', '/wrist_cam/image_raw').value
        self.servo = p('servo', True).value                 # correct the grasp from the wrist camera before descending
        self.servo_heights = list(p('servo_heights', [0.12, 0.06]).value)   # wrist-camera look heights, high to low: the chain error changes as the arm reaches down
        self.servo_max = p('servo_max', 0.04).value         # largest correction accepted (m) from a look in the bowl
        self.look_max = p('look_max', 0.015).value          # largest correction accepted from a wrist look on the table: larger ones were wrong every time (3 Dec: reflections, half-shadowed blocks); the touch-steered grasp retries cover the rest
        self.grip_max = p('grip_max', 0.5).value            # gripper angle above which the jaws closed on more than the block (a square grasp of the Duplo reads about 0.39 in the sim: the pads touch well inboard of the jaw tips)
        self.image_topic = p('image_topic', '/overhead_cam/image_raw').value
        self.state_topic = p('state_topic', '/follower/joint_states').value
        self.command_topic = p('command_topic', '/follower/joint_command').value
        self.enable_service = p('enable_service', '/follower/enable').value
        self.target_topic = p('target_topic', '/target_point').value
        self.rate = p('rate', 30.0).value
        # upright, gripper folded forward and looking down: tip 14 cm out and 29 cm up, clear of the workspace
        self.home = np.array(p('home', [0.0, -1.6, 0.2, 1.25, 0.0, 0.5]).value, float)
        self.speed = p('speed', 0.4).value                  # rad/s for joint-space moves (driver caps at its max_velocity)
        self.hover_z = p('hover_z', 0.08).value             # fixed jaw tip height above the block before descending
        self.grasp_tip_z = p('grasp_tip_z', 0.004).value    # fixed jaw tip height at the grasp (actual, before sag)
        self.sag_per_m = p('sag_per_m', 0.10).value         # model-vs-real droop per metre of reach beyond sag_from_x
        self.sag_from_x = p('sag_from_x', 0.19).value
        self.pitch_deg = p('pitch_deg', 10.0).value
        self.open_angle = p('open_angle', 0.7).value
        self.grasp_margin = p('grasp_margin', 0.008).value  # gap between the fixed jaw tip point and the block face (3 mm put the jaw on the block's edge)
        self.closed_on_air = p('closed_on_air', 0.03).value # gripper angle below which nothing was grasped
        self.thin_hold = p('thin_hold', -0.08).value       # ... except that between this and closed_on_air the jaws hold the block by its 19 mm side: it lies on its side (10 Dec, E29: fourteen closings at -0.010 to -0.030 rad, on nothing -0.144 to -0.153). A grasp for the reset and for move_block, which only have to get the block somewhere; not for a recorded episode
        self._in_reset = False
        self.contact_guard = p('contact_guard', 0.006).value
        self.load_guard = p('load_guard', 0.05).value       # contact when the shoulder_lift + elbow_flex loads (fraction of full torque, joint_states effort) move this far away from their gravity-holding direction relative to a few samples earlier, on two consecutive samples; 0 disables
        self.load_guard_elbow = p('load_guard_elbow', 0.02).value   # ... and the elbow alone by this much: the shoulder's gravity load also falls as the arm reaches down, the elbow's does not (real traces); 0 for the sim, whose elbow does not push on a touch
        self.grasp_to_table = p('grasp_to_table', True).value   # descend for the grasp until the fixed jaw tip touches the table (contact guard), not to a computed height
        self.touch_test = p('touch_test', [0.0, 0.0]).value # non-zero (x, y): no episode, just descend onto the table there and report what each contact guard saw
        self.touch_roll = p('touch_roll', 0.0).value        # wrist roll for the touch test (the grasp uses about 1.2 across a block along y)
        self.touch_press = p('touch_press', 0.12).value     # touch test: the descent stops when the shoulder_lift + elbow_flex load is this far below its level at the start of the descent (two samples running), instead of at the contact guards, so every touch presses equally hard (9 Dec: the guards let some touches press 4-5 cm of command into the mat, two never fired); 0 uses the guards
        self.descent_images = p('descent_images', False).value   # with save_images: save overhead and wrist frames at every descent step (diagnostics)
        self._descent_n = 0
        self.descent_step = p('descent_step', 0.004).value
        self.floor = p('floor', 0.015).value
        self.bowl_xy = p('bowl_xy', [0.0, 0.0]).value       # non-zero: use instead of detecting the bowl
        self.bowl_drop_z = p('bowl_drop_z', 0.14).value
        self.carry_z = p('carry_z', 0.15).value             # fixed jaw tip height for the lift and the carry
        self.place_z = p('place_z', 0.0).value              # > 0: lower the block to this tip height (or until it touches) before opening, instead of dropping from bowl_drop_z
        self.carry_speed = p('carry_speed', 0.4).value      # rad/s while holding the block
        self.keep_roll = p('keep_roll', False).value        # keep the grasp roll through the carry (else roll to 0 over the bowl)
        self.bowl_pitch_deg = p('bowl_pitch_deg', 30.0).value
        self.release_step = p('release_step', 0.012).value  # after opening, move this far toward the moving jaw before lifting (0 disables)
        self.robot_reset = p('robot_reset', False).value    # between episodes, pick the block out of the bowl and put it down at a random spot (not recorded)
        self.reset_area = p('reset_area', [0.17, 0.30, -0.05, 0.20]).value   # x0 x1 y0 y1 (m) for the random spot
        self.reset_to = p('reset_to', [0.0, 0.0, 0.0]).value   # non-zero x, y (m) and block yaw (deg): the reset puts the block there instead of at a random spot
        self.move_block = p('move_block', False).value      # with reset_to: an episode puts the block down at that place instead of in the bowl (table to table; never recorded)
        self.place_tol = p('place_tol', 0.0).value          # > 0: after a put-down the overhead camera checks where the block lies; farther than this (m) from its place it is picked up again where the jaws let go and put down shifted by the miss
        self.place_tries = p('place_tries', 2).value        # at most this many such corrections per put-down
        self.place_yaw_tol_deg = p('place_yaw_tol_deg', 15.0).value   # ... or turned by more than this from the heading asked for
        self.put_step = p('put_step', -0.006).value         # put-down on the table: after opening, move the fixed jaw this far along the jaw heading before lifting. Negative backs it off the block; the release_step used until 10 Dec (+12 mm) pushed the block that far by its top and turned it
        self.fetch_out = p('fetch_out', 0.20).value         # with move_block, a block too near the base for the hover pose is gripped low and drawn outward along the radius until the jaw tip is this far from the pan axis; lifted there
        self.reset_lead = p('reset_lead', 0.016).value      # with reset_to: how far along the jaw heading the block's middle lies from the fixed jaw tip (half its width: the block is held against that jaw; 26 and 32 mm were measured on 10 Dec with the 12 mm push of release_step)
        self.bowl_floor_z = p('bowl_floor_z', 0.01).value   # height of the bowl's floor the block rests on (the descent stops on contact anyway)
        self.bowl_pick_pitch_deg = p('bowl_pick_pitch_deg', 0.0).value   # gripper straight down for the in-bowl pick: the wrist camera bracket stays over the bowl's middle
        self.bowl_look = p('bowl_look', True).value         # wrist look before the in-bowl grasp. Off for a while on 3 Dec (the bowl's shiny interior passed as the block); back on with the silhouette prior, since the overhead estimate alone put the jaw on the block 2 of 5 times (the floor height is a guess and curved)
        self.bowl_radius = p('bowl_radius', 0.10).value
        self.episodes = p('episodes', 1).value
        self.record = p('record', False).value
        self.variation = p('variation', 0.0).value          # 0..1 scales the random variation of each episode
        self.save_images = p('save_images', '').value       # directory for annotated detection images
        self.seed = p('seed', 0).value
        self.dry_run = p('dry_run', False).value            # detect and plan, print, move nothing
        self.use_camera_info = p('use_camera_info', False).value  # take K and D from <camera>/camera_info instead of the calibration files. Off by default: a sim left running publishes camera_info on the same topic names and its idealised intrinsics moved every estimate 2-3 cm (4 Dec)
        self.reset_service = p('reset_service', '').value   # sim: Trigger service that puts the block back (called after each episode)
        self.truth_topic = p('truth_topic', '').value       # sim: PointStamped with the block's true pose; verifies the drop instead of the image

        self.kin = Kinematics(self.scene)
        ws = p('workspace', [0.10, 0.42, -0.33, 0.33]).value   # x0 x1 y0 y1 (m): where the overhead detector accepts the block and the bowl. Wider (from x = 0) to fetch a block left beside the base
        self.per = Perception(Camera(self.extrinsics, self.camera_info or None), workspace=((ws[0], ws[1]), (ws[2], ws[3])))
        self.rng = random.Random(self.seed or None)
        self.wcam = WristCamera(self.wrist_info) if (self.servo and self.wrist_info) else None
        import mujoco
        self.wrist_cam_id = mujoco.mj_name2id(self.kin.m, mujoco.mjtObj.mjOBJ_CAMERA, 'wrist_cam')
        self.q = None
        self.q_time = 0.0
        self.effort = None
        self.last_contact = (None, 0.0, 0.0, 0.0)
        self.yaw_disagrees = False
        self.info_k, self.info_conflict = {}, set()
        self.reset_fails = 0
        self.reset_count = 100   # image tags for resets done from the scene wait
        self.image = None
        self.wrist_image = None
        self.create_subscription(JointState, self.state_topic, self._on_state, 1)
        self.create_subscription(Image, self.image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Image, self.wrist_topic, self._on_wrist, qos_profile_sensor_data)
        from sensor_msgs.msg import CameraInfo
        self.info_seen = set()
        self.camera_model = p('camera_model', 'info').value   # 'info': from camera_info topics; 'scene': from the MuJoCo cameras (sim)
        if self.camera_model == 'scene':
            self.use_camera_info = False
            for which, cam_name in (('overhead', 'overhead_cam'), ('wrist', 'wrist_cam')):
                cid = mujoco.mj_name2id(self.kin.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                K = scene_camera_matrix(self.kin.m, cid, 640, 480)
                if which == 'overhead':
                    self.per.cam.K = K
                elif self.wcam is not None:
                    self.wcam.K, self.wcam.D = K, np.zeros(5)
                self.get_logger().info('%s camera from the scene: fx %.1f fy %.1f cx %.1f cy %.1f, no distortion' % (which, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
        if self.use_camera_info:
            for topic, which in ((self.image_topic, 'overhead'), (self.wrist_topic, 'wrist')):
                info_topic = topic.rsplit('/', 1)[0] + '/camera_info'
                self.create_subscription(CameraInfo, info_topic, lambda m, w=which: self._on_info(m, w), qos_profile_sensor_data)
        self.truth = None
        if self.truth_topic:
            self.create_subscription(PointStamped, self.truth_topic, lambda m: setattr(self, 'truth', (m, time.time())), 10)
            self.truth_yaw = None
            self.create_subscription(Float64, self.truth_topic + '_yaw', lambda m: setattr(self, 'truth_yaw', m.data), 10)
        self.reset_cli = self.create_client(Trigger, self.reset_service) if self.reset_service else None
        self.cmd_pub = self.create_publisher(JointState, self.command_topic, 1)
        # what the expert sees, for RViz / rqt_image_view: /expert/overhead and /expert/wrist (bgr8)
        self.dbg_overhead = self.create_publisher(Image, '/expert/overhead', 1)
        self.dbg_wrist = self.create_publisher(Image, '/expert/wrist', 1)
        self.dbg_overhead_mask = self.create_publisher(Image, '/expert/overhead_mask', 1)   # what the detector sees
        self.dbg_wrist_mask = self.create_publisher(Image, '/expert/wrist_mask', 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.target_pub = self.create_publisher(PointStamped, self.target_topic, latched)
        self.enable_cli = self.create_client(SetBool, self.enable_service) if self.enable_service else None
        self.rec = {n: self.create_client(Trigger, '/recorder/' + n) for n in ('start', 'save', 'discard', 'finish', 'status')}
        self.finish_recorder = p('finish_recorder', True).value   # with record: close the dataset when all episodes are done
        self.log = self.get_logger()

    # ---- I/O ----------------------------------------------------------------------------------
    def _on_state(self, m):
        d = dict(zip(m.name, m.position))
        if all(n in d and math.isfinite(d[n]) for n in JOINTS):
            self.q = np.array([d[n] for n in JOINTS])
            self.q_time = time.time()
            self.effort = np.array(m.effort) if len(m.effort) == len(m.name) else None

    def _on_image(self, m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, -1)[:, :m.width * 3].reshape(m.height, m.width, 3)
        self.image = (a if m.encoding == 'bgr8' else cv2.cvtColor(a, cv2.COLOR_RGB2BGR), time.time())

    def _on_wrist(self, m):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, -1)[:, :m.width * 3].reshape(m.height, m.width, 3)
        self.wrist_image = (a if m.encoding == 'bgr8' else cv2.cvtColor(a, cv2.COLOR_RGB2BGR), time.time())

    def _on_info(self, m, which):
        K = np.array(m.k, float).reshape(3, 3)
        D = np.array(m.d, float) if len(m.d) else np.zeros(5)
        first = self.info_k.setdefault(which, K)
        if np.abs(K - first).max() > 0.5:
            if which not in self.info_conflict:
                self.info_conflict.add(which)
                self.log.error('%s camera_info: a second publisher disagrees (fx %.1f cx %.1f against fx %.1f cx %.1f): is a sim running? keeping the first'
                               % (which, K[0, 0], K[0, 2], first[0, 0], first[0, 2]))
            return
        if which == 'overhead':
            self.per.cam.K = K
        elif self.wcam is not None:
            self.wcam.K, self.wcam.D = K, D
        if which not in self.info_seen:
            self.info_seen.add(which)
            self.log.info('%s camera_info: fx %.1f fy %.1f cx %.1f cy %.1f, distortion %s' % (
                which, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 'none' if not np.any(D) else np.round(D[:2], 3)))

    def show(self, pub, bgr, tag=None):
        """Publish an annotated image, and save it when save_images is set and a tag given."""
        m = Image()
        m.header.stamp = self.get_clock().now().to_msg()
        m.height, m.width, m.encoding, m.step = bgr.shape[0], bgr.shape[1], 'bgr8', bgr.shape[1] * 3
        m.data = np.ascontiguousarray(bgr).tobytes()
        pub.publish(m)
        if self.save_images and tag:
            os.makedirs(self.save_images, exist_ok=True)
            cv2.imwrite(os.path.join(self.save_images, tag + '.png'), bgr)

    def fresh_wrist_image(self, timeout=3.0):
        t = time.time()
        while self.wrist_image is None or self.wrist_image[1] < t + 0.1:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - t > timeout:
                raise Failure('no image on ' + self.wrist_topic)
        return self.wrist_image[0].copy()

    def wrist_look(self, expect_xy, yaw, tag='', z0=0.0, dims=None):
        """Where the wrist camera says the block is, in the model's base frame at the arm's measured
        pose. Model errors cancel in the difference with the overhead estimate, because the planned
        tip position comes from the same model at the same pose. Looks for the white blob nearest
        to where the model expects the block. Returns (xy or None, Detection or None, whole: bool)."""
        img = self.fresh_wrist_image()
        self.kin.set(self.q)
        dims = dims or (DUPLO_WIDTH, DUPLO_HEIGHT, True)
        z_top = z0 + dims[1] + 0.002
        expect_uv = self.project_wrist([*expect_xy, z_top])
        pred = self.predict_silhouette(expect_xy, yaw, z0, dims)
        allowed = None
        if pred is not None:
            # only look where the block can be: its predicted silhouette grown by 3 cm at the block's
            # depth. The lamp's reflection on the glossy table merged with the block otherwise (24000 px
            # blobs at the 6 cm look, 3 Dec)
            depth = float(np.linalg.norm(np.array([*expect_xy, z_top]) - self.kin.d.cam_xpos[self.wrist_cam_id]))
            grow = int(0.03 * self.wcam.K[0, 0] / max(depth, 0.05))
            allowed = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(allowed, pred[4].astype(np.int32).reshape(-1, 2), 255)
            allowed = cv2.dilate(allowed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        det, touches = self.per.find_block_wrist(img, expect_uv, allowed=allowed)
        self.show(self.dbg_wrist_mask, self.per.debug_wrist(img, det, None if pred is None else pred[4],
                  '' if pred is None or det is None else '  blob/predicted area %.2f' % (det.area_px / max(pred[1], 1.0))), (tag + '_mask') if tag else None)
        out = img.copy()
        cv2.drawMarker(out, tuple(int(v) for v in expect_uv), (255, 128, 0), cv2.MARKER_CROSS, 24, 2)
        if det is not None:
            cv2.circle(out, tuple(int(v) for v in det.pixel), 8, (0, 255, 0), 2)
            cv2.putText(out, '%d px' % det.area_px, (int(det.pixel[0]) + 10, int(det.pixel[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        self.show(self.dbg_wrist, out, tag)
        if det is None:
            return None, None, False
        cpos = self.kin.d.cam_xpos[self.wrist_cam_id].copy()
        Rcv = self.kin.d.cam_xmat[self.wrist_cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        d = Rcv @ self.wcam.ray(*det.pixel)
        if d[2] > -1e-3:
            return None, det, False
        p = cpos + (z_top - cpos[2]) / d[2] * d
        # the blob must be about the size of the block's predicted silhouette at this pose: smaller is
        # a bright patch, larger is the block plus something (the bowl interior, a reflection: a
        # 13000 px blob against 8000 predicted moved the estimate 2 cm and the jaw landed on the
        # block, 3 Dec). A block cut by the frame edge may be smaller.
        self.yaw_disagrees = False
        if pred is not None:
            ratio = det.area_px / max(pred[1], 1.0)
            if ratio > 1.5 or (not touches and ratio < 0.5):
                self.log.warning('wrist blob %d px is %.1fx the block silhouette predicted here (%d px); ignoring it' % (det.area_px, ratio, pred[1]))
                return None, det, False
            # the blob's long axis against the predicted silhouette's: a fallen block with its studs
            # sideways gave an overhead yaw about 90 deg off (3 Dec) and the jaws tried to straddle
            # its length. Only when both are clearly elongated and the block is whole.
            if not touches and pred[3] > 1.4 and det.size_px[1] > 0 and det.size_px[0] / det.size_px[1] > 1.4:
                d = abs(((det.yaw - pred[2] + math.pi / 2) % math.pi) - math.pi / 2)
                if d > math.radians(45):
                    self.yaw_disagrees = True
                    self.log.warning('wrist blob long axis is %.0f deg from the predicted silhouette: the yaw estimate is wrong by about 90 deg' % math.degrees(d))
        # The camera looks down at about 45 deg, so the blob is the top face plus a side face and its
        # centroid is not the top-face centre. Instead of back-projecting the centroid, find the block
        # position whose predicted silhouette centroid matches the measured one (two Newton steps).
        measured = np.array(det.pixel)
        est = np.array(expect_xy, float)
        for _ in range(3):
            c0 = self.predict_centroid(est, yaw, z0, dims)
            if c0 is None:
                return p[:2], det, not touches
            J = np.zeros((2, 2))
            for k in range(2):
                e2 = est.copy()
                e2[k] += 0.01
                c2 = self.predict_centroid(e2, yaw, z0, dims)
                if c2 is None:
                    return p[:2], det, not touches
                J[:, k] = (c2 - c0) / 0.01
            step = np.linalg.lstsq(J, measured - c0, rcond=None)[0]
            est = est + np.clip(step, -0.03, 0.03)
            if np.linalg.norm(step) < 0.0005:
                break
        return est, det, not touches

    def predict_centroid(self, block_xy, yaw, z0=0.0, dims=None):
        r = self.predict_silhouette(block_xy, yaw, z0, dims)
        return None if r is None else r[0]

    def predict_silhouette(self, block_xy, yaw, z0=0.0, dims=None):
        """(pixel centroid, area in px) of the block's projected silhouette (box body plus studs, no
        occlusion) in the wrist camera at the pose the model is currently set to. None if behind."""
        w, hgt, studs = dims or (DUPLO_WIDTH, DUPLO_HEIGHT, True)
        c, s = math.cos(yaw), math.sin(yaw)
        pts = []
        for dx in (-DUPLO_LENGTH / 2, DUPLO_LENGTH / 2):
            for dy in (-w / 2, w / 2):
                for dz in (0.0, hgt):
                    pts.append([block_xy[0] + c * dx - s * dy, block_xy[1] + s * dx + c * dy, z0 + dz])
        for dx in ((-0.024, -0.008, 0.008, 0.024) if studs else ()):   # stud tops, 9.6 mm wide, 4.5 mm tall
            for dy in (-0.008, 0.008):
                for ex, ey in ((-0.0048, 0), (0.0048, 0), (0, -0.0048), (0, 0.0048)):
                    pts.append([block_xy[0] + c * (dx + ex) - s * (dy + ey), block_xy[1] + s * (dx + ex) + c * (dy + ey), z0 + hgt + DUPLO_STUD])
        cpos = self.kin.d.cam_xpos[self.wrist_cam_id]
        Rcv = self.kin.d.cam_xmat[self.wrist_cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        cam = (np.asarray(pts) - cpos) @ Rcv
        if np.any(cam[:, 2] <= 0.01):
            return None
        uv = (cam[:, :2] / cam[:, 2:3]) * [self.wcam.K[0, 0], self.wcam.K[1, 1]] + [self.wcam.K[0, 2], self.wcam.K[1, 2]]
        hull = cv2.convexHull(uv.astype(np.float32))
        m = cv2.moments(hull)
        if m['m00'] < 1e-6:
            return None
        (_, _), (rw, rh), ang = cv2.minAreaRect(hull)
        axis = math.radians(ang if rw >= rh else ang + 90.0)
        return np.array([m['m10'] / m['m00'], m['m01'] / m['m00']]), float(m['m00']), axis, max(rw, rh) / max(min(rw, rh), 1.0), hull

    def truth_note(self):
        """' | true block at (x, y, z)' from the sim's truth topic, or '' when there is none."""
        if not self.truth_topic:
            return ''
        rclpy.spin_once(self, timeout_sec=0.05)
        if self.truth is None:
            return ' | no truth yet'
        pt = self.truth[0].point
        return ' | true block at (%.3f, %.3f, %.3f)%s' % (pt.x, pt.y, pt.z, '' if self.truth_yaw is None else ' yaw %.0f' % self.truth_yaw)

    def project_wrist(self, p):
        """Pixel of base-frame point p in the wrist camera at the pose the model is currently set to."""
        cpos = self.kin.d.cam_xpos[self.wrist_cam_id]
        Rcv = self.kin.d.cam_xmat[self.wrist_cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        c = Rcv.T @ (np.asarray(p, float) - cpos)
        uv = self.wcam.K @ (c / c[2])
        return uv[:2]

    def look_pose(self, block_xy, z, pitch, roll, seed, z0=0.0, hgt=DUPLO_HEIGHT):
        """Tip position at height z, same pitch and roll, that puts the block's centre near the middle
        of the wrist image (the camera looks ahead of the jaws, so this is not directly above it)."""
        target = np.array([self.wcam.K[0, 2], self.wcam.K[1, 2] + 70.0])   # a little below centre: less offset needed
        tip = np.array(block_xy, float)
        q = seed
        for _ in range(5):
            q, err = self.kin.ik([*tip, z], pitch, roll, self.open_angle, seed=q)
            uv = self.project_wrist([*block_xy, z0 + hgt])
            e = uv - target
            if np.linalg.norm(e) < 15:
                break
            J = np.zeros((2, 2))
            for k in range(2):
                t2 = tip.copy()
                t2[k] += 0.01
                self.kin.ik([*t2, z], pitch, roll, self.open_angle, seed=q)
                J[:, k] = (self.project_wrist([*block_xy, z0 + hgt]) - uv) / 0.01
            step = np.linalg.lstsq(J, e, rcond=None)[0]
            tip = tip - 0.8 * np.clip(step, -0.04, 0.04)
            off = tip - block_xy
            if np.linalg.norm(off) > 0.10:
                tip = block_xy + off / np.linalg.norm(off) * 0.10
        q, err = self.kin.ik([*tip, z], pitch, roll, self.open_angle, seed=q)
        return q, err, tip

    def sleep(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=min(0.01, max(0.0, end - time.time())))

    def fresh_image(self, timeout=3.0):
        t = time.time()
        while self.image is None or self.image[1] < t + 0.1:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.time() - t > timeout:
                raise Failure('no image on ' + self.image_topic)
        return self.image[0].copy()

    def send(self, q):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(JOINTS)
        m.position = [float(v) for v in q]
        self.cmd_pub.publish(m)

    def call(self, client, request, timeout=10.0):
        if not client.wait_for_service(timeout_sec=2.0):
            raise Failure('service %s not available' % client.srv_name)
        fut = client.call_async(request)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if fut.result() is None:
            raise Failure('service %s timed out' % client.srv_name)
        return fut.result()

    def recorder(self, name):
        if not self.record:
            return
        r = self.call(self.rec[name], Trigger.Request(), timeout=300.0 if name == 'finish' else 10.0)   # finish encodes the last episode first
        self.log.info('recorder %s: %s' % (name, r.message.splitlines()[0]))
        if not r.success and name == 'start':
            raise Failure('recorder refused to start')
        if name == 'start' and r.message.startswith('still encoding'):
            t0 = time.time()      # the start is queued behind the previous episode's encoding: wait for it
            while time.time() - t0 < 180:
                self.sleep(0.5)
                st = self.call(self.rec['status'], Trigger.Request()).message
                if st.startswith('recording'):
                    self.log.info('recorder %s after %.0f s of encoding' % (st, time.time() - t0))
                    return
                if st.startswith('finished'):
                    raise Failure('recorder finished while we waited')
            raise Failure('recorder never started recording')

    # ---- motion -------------------------------------------------------------------------------
    def move(self, target, speed=None, floor=None, settle=0.2, tol=0.05, watch=False, wait=1.0, retry=False):
        """Joint-space straight line, checked in the model before anything is sent."""
        floor = self.floor if floor is None else floor
        self.sleep(0.05)
        if time.time() - self.q_time > 1.0:
            raise Failure('no fresh joint states for %.1f s (driver serial link?)' % (time.time() - self.q_time))
        start = self.q.copy()
        target = np.asarray(target, float)
        # The gripper is never interpolated from its measured angle: while holding the block it reads
        # about 0.39 rad although the command is fully closed, and ramping from there would let go.
        start[5] = target[5]
        path = interpolate(start, target, (speed or self.speed) / self.rate)
        self.kin.set(start)
        z0 = self.kin.zmin()
        d0 = self.kin.self_depth()      # leaving a pose pressed into the rest: see self_tol_on_path
        for k, q in enumerate(path):
            allowed = floor if z0 >= floor else min(floor, z0 + (floor - z0) * (k + 1) / len(path) - 0.004)
            why = self.kin.check(q, allowed, self_tol_on_path(d0, k, len(path)))
            if why:
                raise Failure('move refused at %d/%d: %s' % (k, len(path), why))
        last = time.time()
        for k, q in enumerate(path):
            self.send(q)
            self.sleep(1.0 / self.rate)
            if watch and time.time() - last > 0.5:
                last = time.time()
                self.log.info('  carry %3d%%: gripper %.3f%s' % (100 * (k + 1) // len(path), float(self.q[5]), self.truth_note()))
        end = time.time() + wait      # position servos under gravity settle a little short of the target: do not wait long for them
        while time.time() < end and np.abs(self.q[:5] - target[:5]).max() > tol:
            self.send(target)
            self.sleep(1.0 / self.rate)
        for _ in range(int(settle * self.rate)):
            self.send(target)
            self.sleep(1.0 / self.rate)
        err = float(np.abs(self.q[:5] - target[:5]).max())
        if err > 0.15 and not retry:
            # the arm did not go (a serial drop-out while the path was streamed left it where it was,
            # 3 Dec): stream the path again from where it actually is
            self.log.warning('move: arm is %.2f rad from the target after the move; sending it again' % err)
            return self.move(target, speed, floor, settle, tol, watch, wait, retry=True)
        if err > 0.15:
            self.log.warning('move: arm still %.2f rad from the target' % err)
        return err

    def tip_z_measured(self):
        self.kin.set(self.q)
        return float(self.kin.point(JAW_TIP)[2])

    def arm_load(self):
        """Measured load (fraction of full torque) on shoulder_lift, elbow_flex, wrist_flex, or None."""
        if self.effort is None or len(self.effort) < 4 or not np.all(np.isfinite(self.effort[LOAD_JOINTS])):
            return None
        return np.array(self.effort[LOAD_JOINTS], float)

    def hold(self, q, seconds):
        for _ in range(int(seconds * self.rate)):
            self.send(q)
            self.sleep(1.0 / self.rate)

    def air_below(self):
        """Gripper angle at or below which a closing got nothing. The reset and move_block also take a
        block held by its thin side (thin_hold); a recorded episode does not."""
        return self.thin_hold if (self.move_block or self._in_reset) else self.closed_on_air

    def note_side(self, what, grip):
        if grip <= self.closed_on_air:
            self.log.warning('%s: the jaws hold the block by its 19 mm side (gripper %.3f rad): the block lies on its side' % (what, grip))

    def descend(self, xy, z_from, z_to, pitch, roll, grip, press=0.0, seed=None):
        """Straight down with the fixed jaw tip, re-solving IK each step; stops early on contact.

        Two contact guards run together. Load: on a touch the position loop pushes, so the
        shoulder_lift and elbow_flex loads move away from the sign they hold gravity with (the
        Feetech load register is linear in torque; the sim publishes actuator force the same way).
        The metric is that movement, summed over the two joints, relative to the median load a few
        samples earlier; it fires on two consecutive samples above `load_guard` in which the elbow's
        share also exceeds `load_guard_elbow`. Real traces (3 Dec): a touch ramps the push by
        0.03-0.05 per sample on both joints and it keeps growing while the command advances;
        free-descent events (the stick-slip when the arm starts moving, the shoulder's gravity
        load falling as the arm reaches down, up to 0.07 at x 0.28) leave the elbow within 0.01,
        so the elbow share is what tells a touch from reach. Holding the command
        still to confirm does not work here: with the goal stationary the elbow load relaxes within
        a sample, which looked like a transient. Lag: the measured tip height falling behind the
        command by `contact_guard` relative to a few samples earlier, confirmed by holding the
        command still (the stick-slip at the start of a descent lags 10-15 mm and then catches up;
        a touch does not). The chain deflects 1-2 cm under 10 % torque, so the measured height
        keeps following the command after a touch and the lag guard is late: it is the backup."""
        q, _ = self.kin.ik([xy[0], xy[1], z_from], pitch, roll, grip, seed=seed)
        lags, loads, pushes = [], [], []
        z = z_from
        self.trace = []
        hold_sign = None   # +1/-1: sign shoulder_lift carries gravity with at the start of the descent
        level = lag0 = None   # press mode: summed load and model lag early in the descent
        while z > z_to + 1e-6:
            z = max(z_to, z - self.descent_step)
            q, err = self.kin.ik([xy[0], xy[1], z], pitch, roll, grip, seed=q)
            if err > 0.004:
                raise Failure('unreachable at z %.3f (ik error %.1f mm)' % (z, err * 1000))
            self.send(q)
            self.sleep(1.0 / self.rate)
            lags.append(self.tip_z_measured() - z)
            if self.descent_images and self.save_images:
                self._descent_n += 1
                tag = 'descent%03d_z%+04d' % (self._descent_n, int(round(z * 1000)))
                if self.image is not None:
                    self.show(self.dbg_overhead, self.image[0], tag + '_overhead')
                if self.wrist_image is not None:
                    self.show(self.dbg_wrist, self.wrist_image[0], tag + '_wrist')
            load = self.arm_load()
            if press > 0 and load is not None:
                # touch test: no contact guards; press until the summed load is `press` below its early level
                # (backstop: the readings 15 mm further above the command than they were early on)
                loads.append(load)
                self.trace.append((z, self.tip_z_measured(), *load, *self.q[:5], *q[:5]))
                if hold_sign is None and len(loads) >= 3:
                    hold_sign = 1.0 if float(np.median([l[0] for l in loads])) >= 0 else -1.0
                if len(loads) == 11:
                    level = float(np.median([hold_sign * (l[0] + l[1]) for l in loads[3:11]]))
                    lag0 = float(np.median(lags[3:11]))
                if level is not None:
                    drop = [level - hold_sign * (l[0] + l[1]) for l in loads[-2:]]
                    if min(drop) > press or lags[-1] - lag0 > 0.015:
                        self.log.info('pressed to tip z %.3f (summed load %.3f below its early level %+.3f; model lag %.1f mm, early %.1f mm): stopping descent' % (
                            z, drop[-1], hold_sign * level, lags[-1] * 1000, lag0 * 1000))
                        self.last_contact = ('press' if min(drop) > press else 'press-lag', z, drop[-1], 0.0)
                        return q, z
                continue
            if load is not None:
                loads.append(load)
                self.trace.append((z, self.tip_z_measured(), *load, *self.q[:5], *q[:5]))
                if hold_sign is None and len(loads) >= 3:
                    hold_sign = 1.0 if float(np.median([l[0] for l in loads])) >= 0 else -1.0
                base = np.median(loads[-10:-3], axis=0) if len(loads) >= 7 else None
                push_el = float(hold_sign * (base[1] - load[1])) if base is not None else 0.0
                push = float(hold_sign * (base[0] - load[0])) + push_el if base is not None else 0.0
                pushes.append(push if push_el > self.load_guard_elbow else min(push, 0.0))
                if self.load_guard > 0 and len(pushes) >= 2 and min(pushes[-2:]) > self.load_guard:
                    self.log.info('contact at tip z %.3f (push %.2f, %.2f on consecutive samples: shoulder_lift %+.3f -> %+.3f, elbow_flex %+.3f -> %+.3f; model lag %.1f mm): stopping descent' % (
                        z, pushes[-2], pushes[-1], base[0], load[0], base[1], load[1], lags[-1] * 1000))
                    self.last_contact = ('load', z, pushes[-1], max(pushes[:-6] or [0.0]))
                    return q, z
            if len(lags) >= 7 and lags[-1] - float(np.median(lags[-10:-3])) > self.contact_guard:
                # the arm is behind the command: a touch, or the stick-slip / velocity cap. Hold the
                # command still and look again: a lag that persists with nothing moving is a touch.
                self.hold(q, 0.4)
                lag_now = self.tip_z_measured() - z
                if lag_now - float(np.median(lags[-10:-3])) > self.contact_guard:
                    self.log.info('contact at tip z %.3f (model lag %.1f mm after holding; largest push seen %.2f): stopping descent' % (z, (lag_now - np.median(lags[-10:-3])) * 1000, max(pushes[:-6] or [0.0])))
                    self.last_contact = ('lag', z, lag_now - float(np.median(lags[-10:-3])), max(pushes[:-6] or [0.0]))
                    return q, z
                lags = []   # it caught up: re-baseline and carry on
        self.hold(q, 0.25)
        self.last_contact = (None, z, 0.0, max(pushes or [0.0]))
        return q, z

    def touch_table(self, xy):
        """Diagnostic: from home, hover 8 cm over (x, y) and descend onto the bare table until a contact
        guard fires (or 3 cm below the model's table, which would mean neither did); then back up."""
        hover_z, below, roll = self.hover_z, -0.03, self.touch_roll
        q_hover, err = self.kin.ik([xy[0], xy[1], hover_z], self.pitch_deg, roll, self.open_angle)
        if err > 0.003:
            raise Failure('touch test: hover pose unreachable (%.1f mm)' % (err * 1000))
        self.move(self.home)
        self.move(q_hover)
        self.sleep(0.5)
        load0 = self.arm_load()
        self.log.info('touch test at (%.3f, %.3f): descending from %.3f; load at hover %s; pitch %.1f roll %.2f gripper %.2f' % (xy[0], xy[1], hover_z, None if load0 is None else np.round(load0, 3).tolist(), self.pitch_deg, roll, self.open_angle))
        q, z = self.descend(xy, hover_z, below, self.pitch_deg, roll, self.open_angle, press=self.touch_press)
        which, z, size, peak = self.last_contact
        self.log.info('touch trace (z_cmd z_meas | load shoulder_lift elbow_flex wrist_flex | measured joints 1-5 | commanded joints 1-5):\n' + '\n'.join(
            '  %+.3f %+.3f | %+.3f %+.3f %+.3f | %+.4f %+.4f %+.4f %+.4f %+.4f | %+.4f %+.4f %+.4f %+.4f %+.4f' % row for row in self.trace))
        self.log.info('touch test: %s at commanded tip z %.3f (measured tip z %.3f); largest free-descent push %.2f; load now %s' % (
            'no contact detected' if which is None else which + ' guard fired', z, self.tip_z_measured(), peak, np.round(self.arm_load(), 3).tolist() if self.arm_load() is not None else None))
        self.move(q_hover, floor=-0.05)
        self.move(self.home)

    def set_gripper(self, q, angle, seconds=0.6, until_still=False):
        """Command the gripper to `angle` while holding the arm at q. The driver moves the jaws at
        no more than its max_velocity (0.5 rad/s), so a full close takes about two seconds; with
        until_still it waits until the measured angle stops changing (or 3 s)."""
        q = q.copy()
        q[5] = angle
        end = time.time() + (3.0 if until_still else seconds)
        hist = []
        while time.time() < end:
            self.send(q)
            self.sleep(1.0 / self.rate)
            if until_still:
                hist.append(float(self.q[5]))
                if len(hist) > int(0.3 * self.rate) and abs(hist[-1] - hist[-int(0.3 * self.rate)]) < 0.01 and len(hist) > int(0.5 * self.rate):
                    break
        return q

    def enable(self, on):
        if self.enable_cli is None:
            return
        r = self.call(self.enable_cli, SetBool.Request(data=on))
        self.log.info('enable %s: %s' % (on, r.message))
        if not r.success:
            raise Failure('enable failed')

    # ---- episode ------------------------------------------------------------------------------
    def vary(self, nominal, spread):
        return nominal + self.variation * self.rng.uniform(-spread, spread)

    def wait_for_scene(self):
        """Block on the table outside the bowl, and the bowl. Polls until both are seen."""
        last = 0
        last_reset = 0.0
        if not self.dry_run and self.q is not None and np.abs(self.q[:5] - self.home[:5]).max() > 0.1:
            self.move(self.home)     # the arm would hide the block from the overhead camera
        while rclpy.ok():
            img = self.fresh_image()
            bowl = self.find_bowl(img)
            block = self.per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=self.bowl_radius + 0.03)
            self.show(self.dbg_overhead, self.per.annotate(img, block, bowl))
            self.show(self.dbg_overhead_mask, self.per.debug_overhead(img, block, bowl, self.bowl_radius + 0.03))
            if block is not None and bowl is not None:
                self.reset_fails = 0
                return img, block, bowl
            if block is None and bowl is not None and self.robot_reset and not self.dry_run and time.time() - last_reset > 20 and self.reset_fails < 3:
                # nothing on the table: if the block is in the bowl, get it out ourselves (three goes, then
                # leave it for a person rather than wear the arm out on an impossible pick)
                last_reset = time.time()
                try:
                    self.reset_block(self.reset_count)
                    self.reset_count += 1
                    self.reset_fails = 0
                    continue
                except Failure as e:
                    self.reset_fails += 1
                    self.log.info('waiting: %s%s' % (e, '; giving up on robot resets until the block is put on the table' if self.reset_fails >= 3 else ''))
                    self.move(self.home)
            if time.time() - last > 5:
                self.log.info('waiting: block %s, bowl %s' % ('seen' if block else 'not seen', 'seen' if bowl else 'not seen'))
                last = time.time()
            self.sleep(0.5)
        raise Failure('shutdown')

    def find_bowl(self, img):
        if any(self.bowl_xy):
            from so100_expert.perception import Detection
            return Detection(np.array(self.bowl_xy, float), 0.0, tuple(self.per.cam.project([*self.bowl_xy, 0.0])), 0, (0, 0))
        return self.per.find_bowl(img)

    def episode(self, n):
        img, block, bowl = self.wait_for_scene()
        self.show(self.dbg_overhead, self.per.annotate(img, block, bowl), 'ep%03d_before' % n)
        self.log.info('episode %d: block at (%.3f, %.3f) yaw %.0f deg, %d px, %s; bowl at (%.3f, %.3f)' % (
            n, block.xy[0], block.xy[1], math.degrees(block.yaw), block.area_px, 'upright' if block.upright else 'ON ITS SIDE (19 mm across, 32 mm tall)', bowl.xy[0], bowl.xy[1]))
        dims = (block.width, block.height, block.studs)
        bright0 = self.per.bright_near(img, bowl.xy, self.bowl_radius)
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base'
        msg.point.x, msg.point.y, msg.point.z = float(block.xy[0]), float(block.xy[1]), 0.0
        self.target_pub.publish(msg)

        # plan the grasp: jaw axis across the block's width, fixed jaw against one long face
        pitch = self.vary(self.pitch_deg, 8.0)
        hover_z = self.vary(self.hover_z, 0.02)
        centre = np.array([block.xy[0], block.xy[1], block.height / 2])
        roll = self.kin.roll_for_heading(centre, pitch, block.yaw + math.pi / 2)
        self.kin.ik(centre, pitch, roll, self.open_angle)
        h = self.kin.jaw_heading()
        along = np.array([math.cos(h), math.sin(h)])
        tip_xy = block.xy - (block.width / 2 + self.grasp_margin) * along
        sag = max(0.0, tip_xy[0] - self.sag_from_x) * self.sag_per_m
        grasp_z = self.grasp_tip_z + sag
        if not block.upright:
            # a block on its side is 32 mm tall: with the jaw tips at the table the real moving jaw's
            # closing arc passes over it and the jaws shut underneath (0 of 5, 3 Dec). The jaws catch
            # things up to about 15 mm above the tip plane, so grip it with the tips 17 mm up
            grasp_z = block.height - 0.015
        q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle)
        if err > 0.003:
            if self.move_block:
                return self.fetch_close(n, block, bowl)
            raise Failure('hover pose unreachable (%.1f mm)' % (err * 1000))
        q_grasp, err = self.kin.ik([*tip_xy, grasp_z], pitch, roll, self.open_angle, seed=q_hover)
        if err > 0.003:
            raise Failure('grasp pose unreachable (%.1f mm)' % (err * 1000))
        why = self.kin.check(q_grasp, -0.01)
        if why:
            raise Failure('grasp pose: ' + why)
        drop = np.array([bowl.xy[0], bowl.xy[1], self.bowl_drop_z])
        q_drop, err = self.kin.ik(drop, self.bowl_pitch_deg, roll if self.keep_roll else 0.0, self.open_angle)
        if err > 0.006:
            raise Failure('drop pose unreachable (%.1f mm)' % (err * 1000))
        self.log.info('plan: roll %.2f pitch %.0f hover %.3f grasp tip z %.3f (sag %.1f mm)' % (roll, pitch, hover_z, grasp_z, sag * 1000))
        if self.move_block:
            self.put_down_plan(bowl, q_hover)     # Failure before anything moves if the place is out of reach
        if self.dry_run:
            self.kin.set(q_grasp)
            self.log.info('dry run: hover q %s, grasp q %s (model zmin %.1f mm), drop q %s' % (
                np.round(q_hover, 2), np.round(q_grasp, 2), self.kin.zmin() * 1000, np.round(q_drop, 2)))
            return 0.0, grasp_z

        # go
        self.move(self.home)
        self.set_gripper(self.q, self.open_angle, 0.3)
        speed = self.vary(self.speed, 0.1)
        if self.wcam is not None:
            # look from above with the wrist camera and shift the whole plan by what it sees
            q_look = q_hover
            looks = 0
            yaw_flipped = False
            for z_look in self.servo_heights:
              q_look, err, look_tip = self.look_pose(block.xy, z_look, pitch, roll, q_look, hgt=block.height)
              if err > 0.02:   # the look only needs a known pose, not an exact one
                self.log.warning('centred look pose unreachable (%.0f mm); looking from above the block instead' % (err * 1000))
                q_look, err = self.kin.ik([*tip_xy, z_look], pitch, roll, self.open_angle, seed=q_hover)
                if err > 0.02:
                    raise Failure('look pose unreachable (%.1f mm)' % (err * 1000))
              why = self.kin.check(q_look, min(self.floor, z_look - 0.02))
              if why:
                raise Failure('look pose: ' + why)
              self.move(q_look, speed=speed)
              for attempt in range(2):
                looks += 1
                seen, det, whole = self.wrist_look(block.xy, block.yaw, 'ep%03d_look%d' % (n, looks), dims=dims)
                if self.yaw_disagrees and not yaw_flipped:
                    yaw_flipped = True
                    block.yaw = block.yaw + math.pi / 2
                    roll, h, along, tip_xy = self.grasp_plan(block.xy, block.yaw, pitch, width=block.width)
                    self.log.warning('yaw flipped to %.0f deg; roll now %.2f' % (math.degrees(block.yaw), roll))
                    q_look, _, _ = self.look_pose(block.xy, z_look, pitch, roll, q_look, hgt=block.height)
                    self.move(q_look, speed=speed)
                    continue
                if seen is None:
                    self.log.warning('wrist camera: block not found (%s); keeping the overhead estimate' % ('no blob near the expected pixel' if det is None else 'ray not downward'))
                    break
                full = seen - block.xy
                if not whole:
                    # a block cut by the frame has a biased silhouette centroid; the across-jaw component
                    # alone wandered +-2 cm at the 6 cm look (3 Dec), so a cut blob gives no correction
                    self.log.info('wrist look %d at %.2f m: block cut by the frame edge (%d px): no correction' % (looks, z_look, det.area_px))
                    break
                delta = full
                self.log.info('wrist look %d at %.2f m: block seen at (%.3f, %.3f): %.1f mm from the overhead estimate, %.1f mm across the jaws, %s (%d px blob at %s)' % (
                    looks, z_look, seen[0], seen[1], np.linalg.norm(full) * 1000, float(full @ along) * 1000,
                    'whole block in view' if whole else 'cut by the frame edge', det.area_px, tuple(int(v) for v in det.pixel)))
                if np.linalg.norm(delta) > self.look_max:
                    self.log.warning('wrist correction %.0f mm exceeds look_max (%.0f mm); ignoring it' % (np.linalg.norm(delta) * 1000, self.look_max * 1000))
                    break
                tip_xy = tip_xy + delta
                block.xy = block.xy + delta
                if np.linalg.norm(delta) < 0.003:
                    break
                q_look, _, _ = self.look_pose(block.xy, z_look, pitch, roll, q_look, hgt=block.height)
                self.move(q_look, speed=speed)
            sag = max(0.0, tip_xy[0] - self.sag_from_x) * self.sag_per_m
            grasp_z = (self.grasp_tip_z + sag) if block.upright else (block.height - 0.015)
            hover_z = min(hover_z, max(self.servo_heights[-1], grasp_z + 0.03))   # no point climbing back above the last look
            q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle, seed=q_look)
            if err > 0.003:
                raise Failure('corrected hover pose unreachable (%.1f mm)' % (err * 1000))
        if self.wcam is not None:
            self.move(self.home, speed=speed)     # the wrist look is the expert's business, not part of the demonstration
        self.recorder('start')
        self.sleep(self.vary(0.3, 0.2))
        self.move(q_hover, speed=speed)
        self.log.info('at hover%s' % self.truth_note())
        if self.grasp_to_table:
            # The fixed jaw tip is planned 8 mm outside the block, so it should meet the table, not the
            # block. The looks' estimate is sometimes 1-3 cm off (pose-dependent camera and chain error,
            # 3 Dec), so the touch is the arbiter: a contact at block height means the jaw is on the
            # block, move the tip 15 mm outward and try again; closing on air after a table contact
            # means the block is not between the jaws, move 12 mm inward and try again. Three goes.
            for attempt in range(3):
                # an upright block: go to the table and let the touch stop us. On its side: go to the
                # grasp height (the touch guards stay on as a backstop)
                q, z = self.descend(tip_xy, hover_z, grasp_z - (0.025 if block.upright else 0.0), pitch, roll, self.open_angle)
                z_meas = self.tip_z_measured()
                on_block = self.last_contact[0] is not None and z_meas > grasp_z + 0.010
                if on_block and attempt < 2:
                    self.log.warning('contact at measured tip z %.3f: the jaw is on the block; moving the tip 15 mm outward' % z_meas)
                    self.move(q_hover, speed=speed)
                    tip_xy = tip_xy - 0.015 * along
                    q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle, seed=q_hover)
                    if err > 0.003:
                        raise Failure('retry hover pose unreachable (%.1f mm)' % (err * 1000))
                    self.move(q_hover, speed=speed)
                    continue
                if self.last_contact[0] is not None and block.upright:
                    # ease the push off by 4 mm. On the real arm the measured tip is at or below the
                    # command (the chain deflects under the push); when the tip stopped above the command
                    # it rests on something, and backing off from the measured height closed the jaws on
                    # the top few millimetres of the block, which then hooked on the jaw at the place
                    z = (z if z_meas > z else z_meas) + 0.004
                    q, _ = self.kin.ik([*tip_xy, z], pitch, roll, self.open_angle, seed=q)
                    self.hold(q, 0.2)
                elif block.upright:
                    self.log.warning('grasp descent reached %.3f without a contact: closing there' % z)
                q = self.set_gripper(q, GRIPPER_CLOSED, until_still=True)
                grip = float(self.q[5])
                if grip <= self.air_below() and not on_block and attempt < 2:
                    self.log.warning('closed on air (gripper %.3f): the block is not between the jaws; moving the tip 12 mm inward' % grip)
                    self.set_gripper(q, self.open_angle, 0.4)
                    self.move(q_hover, speed=speed)
                    tip_xy = tip_xy + 0.012 * along
                    q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle, seed=q_hover)
                    if err > 0.003:
                        raise Failure('retry hover pose unreachable (%.1f mm)' % (err * 1000))
                    self.move(q_hover, speed=speed)
                    continue
                break
        else:
            q, z = self.descend(tip_xy, hover_z, grasp_z, pitch, roll, self.open_angle)
            q = self.set_gripper(q, GRIPPER_CLOSED, until_still=True)
            grip = float(self.q[5])
        self.show(self.dbg_wrist, self.fresh_wrist_image(), 'ep%03d_grasp_wrist' % n)
        if not (self.air_below() < grip < self.grip_max):
            self.set_gripper(q, self.open_angle, 0.4)
            self.move(q_hover, speed=speed)
            raise Failure('grasp %s (gripper %.3f rad)' % ('closed on air' if grip <= self.air_below() else 'closed on more than the block', grip))
        self.log.info('grasped: gripper %.3f rad at tip z %.3f, block estimate (%.3f, %.3f)%s' % (grip, z, block.xy[0], block.xy[1], self.truth_note()))
        self.note_side('episode %d' % n, grip)
        q_lift, _ = self.kin.ik([*tip_xy, self.carry_z], pitch, roll, GRIPPER_CLOSED, seed=q)
        self.move(q_lift, speed=self.carry_speed, floor=-0.01, watch=bool(self.truth_topic))
        self.log.info('after lift: gripper %.3f rad%s' % (float(self.q[5]), self.truth_note()))
        if float(self.q[5]) <= self.air_below():
            raise Failure('block lost during the lift')
        self.show(self.dbg_wrist, self.fresh_wrist_image(), 'ep%03d_lift_wrist' % n)
        self.show(self.dbg_overhead, self.fresh_image(), 'ep%03d_lift_overhead' % n)
        if self.move_block:
            self.put_down(self.put_down_plan(bowl, q_lift), 'move')
            self.show(self.dbg_overhead, self.fresh_image(), 'ep%03d_after' % n)
            return grip, z
        # carry at height, then come down over the bowl
        q_above, err = self.kin.ik([bowl.xy[0], bowl.xy[1], max(self.carry_z, self.bowl_drop_z)], self.bowl_pitch_deg, roll if self.keep_roll else 0.0, GRIPPER_CLOSED, seed=q_drop)
        if err > 0.01:
            raise Failure('carry pose unreachable (%.1f mm)' % (err * 1000))
        self.move(q_above, speed=self.carry_speed, watch=bool(self.truth_topic))
        self.log.info('over the bowl: gripper %.3f rad%s' % (float(self.q[5]), self.truth_note()))
        carry_roll = roll if self.keep_roll else 0.0
        if self.place_z > 0:
            # place: straight down over the bowl until the block (or the jaw) touches, then open
            q_carry, z_rel = self.descend(bowl.xy, max(self.carry_z, self.bowl_drop_z), self.place_z, self.bowl_pitch_deg, carry_roll, GRIPPER_CLOSED)
            self.log.info('placing at tip z %.3f%s' % (z_rel, self.truth_note()))
        else:
            q_carry = q_drop.copy()
            q_carry[5] = GRIPPER_CLOSED
            self.move(q_carry, speed=self.carry_speed)
            self.sleep(self.vary(0.2, 0.15))
            self.log.info('releasing%s' % self.truth_note())
        self.set_gripper(q_carry, self.open_angle, until_still=True)
        self.sleep(0.3)
        self.log.info('released: gripper %.3f rad%s' % (float(self.q[5]), self.truth_note()))
        self.show(self.dbg_wrist, self.fresh_wrist_image(), 'ep%03d_release_wrist' % n)
        # step away from the block before lifting: a block grasped with the gripper leaning across
        # the jaws (large wrist roll) still leans on the fixed pad after the moving jaw opens, and the
        # pad's friction carried it home (sim: every block grasped at yaw 45-70 deg, 3 Dec)
        up_xy = np.array(bowl.xy, float)
        if self.release_step > 0:
            self.kin.set(q_carry)
            h = self.kin.jaw_heading()
            up_xy = up_xy + self.release_step * np.array([math.cos(h), math.sin(h)])   # the moving jaw is on +heading
            q_side, err = self.kin.ik([*up_xy, z_rel if self.place_z > 0 else self.bowl_drop_z], self.bowl_pitch_deg, carry_roll, self.open_angle, seed=q_carry)
            if err < 0.005:
                self.move(q_side, speed=speed, floor=-0.01)
                self.log.info('stepped %.0f mm off the block%s' % (self.release_step * 1000, self.truth_note()))
            else:
                up_xy = np.array(bowl.xy, float)
        q_up, _ = self.kin.ik([up_xy[0], up_xy[1], max(self.carry_z, self.bowl_drop_z)], self.bowl_pitch_deg, carry_roll, self.open_angle, seed=q_carry)
        self.move(q_up, speed=speed, floor=-0.01)
        self.move(self.home, speed=speed)
        self.sleep(0.3)
        self.log.info('home: gripper %.3f rad%s' % (float(self.q[5]), self.truth_note()))

        # verify: the block is gone from where it was, and the bowl got brighter by about a block's
        # worth of pixels (inside the blue bowl the white block takes a blue cast, so no colour test)
        img = self.fresh_image()
        still_there = self.per.find_block(img, exclude_xy=bowl.xy, exclude_radius=self.bowl_radius + 0.03)
        moved = still_there is None or np.linalg.norm(still_there.xy - block.xy) > 0.04
        bright1 = self.per.bright_near(img, bowl.xy, self.bowl_radius)
        ppm = self.per.cam.pixels_per_metre(0.0)
        expect = DUPLO_WIDTH * 2 * DUPLO_WIDTH * ppm * ppm
        self.show(self.dbg_overhead, self.per.annotate(img, still_there, bowl), 'ep%03d_after' % n)
        if self.truth_topic:
            t = time.time()
            while self.truth is None or self.truth[1] < t:
                rclpy.spin_once(self, timeout_sec=0.05)
                if time.time() - t > 3:
                    raise Failure('no block truth on ' + self.truth_topic)
            pt = self.truth[0].point
            d = float(np.hypot(pt.x - bowl.xy[0], pt.y - bowl.xy[1]))
            self.log.info('verify (truth): block at (%.3f, %.3f, %.3f), %.0f mm from the bowl centre' % (pt.x, pt.y, pt.z, d * 1000))
            if d > self.bowl_radius:
                raise Failure('block landed %.0f mm from the bowl centre' % (d * 1000))
            return grip, z
        in_bowl = self.per.find_block_in_bowl(img, bowl.xy, self.bowl_radius, self.bowl_floor_z + DUPLO_HEIGHT)
        self.log.info('verify: bright pixels in the bowl %d -> %d (block is about %d); block blob in the bowl: %s' % (
            bright0, bright1, expect, 'none' if in_bowl is None else '%d px' % in_bowl.area_px))
        if not moved:
            raise Failure('block still where it was')
        # either test: the brightness gain misses a block that lands on the bowl's own highlight (2 of 39)
        if bright1 - bright0 < 0.3 * expect and in_bowl is None:
            raise Failure('block not seen in the bowl')
        return grip, z

    def fetch_close(self, n, block, bowl):
        """With move_block: a block too near the base for the hover pose (about 0.13 m from the pan axis
        and nearer; the trials of 10 Dec left it there twice, E29). The arm cannot get above it, so:
        come in along the radius with the open jaws at the height the arm reaches over the block, go
        down, grip, draw the block outward at that height, lift where the arm can, and put it down at
        its place. No wrist look, one go: on a miss the caller looks again."""
        grasp_z = self.grasp_tip_z if block.upright else block.height - 0.015
        need = 0.03 if block.upright else 0.04      # jaw tips over the block on the way in
        r_block = float(np.linalg.norm(block.xy))
        best = None
        for pitch in (self.pitch_deg, 0.0, 20.0, -10.0, 30.0, -20.0):
            centre = np.array([block.xy[0], block.xy[1], block.height / 2])
            r0 = self.kin.roll_for_heading(centre, pitch, block.yaw + math.pi / 2)
            for roll in [r0] + [r for r in (r0 + math.pi, r0 - math.pi) if -ROLL_MAX <= r <= ROLL_MAX]:
                q, err = self.kin.ik(centre, pitch, roll, self.open_angle)
                if err > 0.005:
                    continue
                h = self.kin.jaw_heading()
                along = np.array([math.cos(h), math.sin(h)])
                tip = block.xy - (block.width / 2 + self.grasp_margin) * along
                q, err = self.kin.ik([*tip, grasp_z], pitch, roll, self.open_angle)
                if err > 0.003 or self.kin.check(q, -0.01):
                    continue
                top, q_top = grasp_z, q
                for z in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
                    if z <= top:
                        continue
                    qz, err = self.kin.ik([*tip, z], pitch, roll, self.open_angle, seed=q_top)
                    if err > 0.003 or self.kin.check(qz, -0.01):
                        break
                    top, q_top = z, qz
                if top < need - 1e-6:
                    continue
                u = tip / np.linalg.norm(tip)
                path, s, qp = [], 0.0, q_top
                while np.linalg.norm(tip + s * u) < self.fetch_out:
                    s += 0.01
                    qp, err = self.kin.ik([*(tip + s * u), top], pitch, roll, self.open_angle, seed=qp)
                    if err > 0.003 or self.kin.check(qp, -0.005):
                        path = None
                        break
                    path.append(qp)
                if not path:
                    continue
                q_high, err = self.kin.ik([*(tip + s * u), self.carry_z], pitch, roll, self.open_angle, seed=path[-1])
                if err > 0.004:
                    continue
                if best is None or top > best[0] + 1e-6:
                    best = (top, pitch, roll, tip, q_top, path, q_high)
        if best is None:
            raise Failure('block at (%.3f, %.3f), %.2f m from the pan axis, cannot be reached, not even low' % (block.xy[0], block.xy[1], r_block))
        top, pitch, roll, tip, q_top, path, q_high = best
        plan = self.put_down_plan(bowl, q_high)     # Failure before anything moves if the place is out of reach
        self.log.info('fetch: block %.2f m from the pan axis, no hover pose there: gripping it low (pitch %.0f, roll %.2f, jaw tip at (%.3f, %.3f)) and drawing it out %d cm at tip z %.2f' % (
            r_block, pitch, roll, tip[0], tip[1], len(path), top))
        if self.dry_run:
            return 0.0, grasp_z
        closed = lambda q: np.array([*q[:5], GRIPPER_CLOSED])    # noqa: E731
        self.move(self.home)
        self.set_gripper(self.q, self.open_angle, 0.3)
        self.move(q_high, speed=self.speed)
        for q in path[::-1] + [q_top]:              # down at the far end, then inward along the radius
            self.move(q, speed=self.speed, floor=-0.01, settle=0.05)
        q, z = self.descend(tip, top, grasp_z - (0.025 if block.upright else 0.0), pitch, roll, self.open_angle, seed=q_top)
        z_meas = self.tip_z_measured()
        on_block = self.last_contact[0] is not None and z_meas > grasp_z + 0.010
        if self.last_contact[0] is not None and block.upright and not on_block:
            z = (z if z_meas > z else z_meas) + 0.004
            q, _ = self.kin.ik([*tip, z], pitch, roll, self.open_angle, seed=q)
            self.hold(q, 0.2)
        grip = -1.0
        if not on_block:
            q = self.set_gripper(q, GRIPPER_CLOSED, until_still=True)
            grip = float(self.q[5])
        if on_block or not (self.air_below() < grip < self.grip_max):
            self.set_gripper(q, self.open_angle, 0.4)
            for q_back in [q_top] + path + [q_high]:
                self.move(q_back, speed=self.speed, floor=-0.01, settle=0.05)
            self.move(self.home, speed=self.speed)
            raise Failure('fetch: %s' % ('the jaw came down on the block (contact at tip z %.3f)' % z_meas if on_block else 'grasp closed on %s (gripper %.3f rad)' % ('air' if grip <= self.air_below() else 'more than the block', grip)))
        self.log.info('fetch: grasped, gripper %.3f rad at tip z %.3f%s' % (grip, z, self.truth_note()))
        self.note_side('fetch', grip)
        for q_out in [q_top] + path:
            self.move(closed(q_out), speed=self.carry_speed, floor=-0.01, settle=0.05)
        self.move(closed(q_high), speed=self.carry_speed, floor=-0.01, watch=bool(self.truth_topic))
        self.log.info('fetch: drawn out and lifted: gripper %.3f rad%s' % (float(self.q[5]), self.truth_note()))
        if float(self.q[5]) <= self.air_below():
            raise Failure('fetch: block lost while it was drawn out')
        self.put_down(plan, 'move')
        self.show(self.dbg_overhead, self.fresh_image(), 'ep%03d_after' % n)
        return grip, z

    def grasp_plan(self, xy, yaw, pitch, z0=0.0, prefer_toward=None, width=DUPLO_WIDTH):
        """(roll, heading, along, tip_xy) for a grasp across the block's width. With prefer_toward
        (an xy), the side is chosen so the open moving jaw is nearer that point (inside the bowl it
        must stay clear of the wall), trying the opposite roll when the wrist can reach it."""
        centre = np.array([xy[0], xy[1], z0 + DUPLO_HEIGHT / 2])
        roll = self.kin.roll_for_heading(centre, pitch, yaw + math.pi / 2)
        cands = [roll]
        if prefer_toward is not None:
            cands += [r for r in (roll + math.pi, roll - math.pi) if -ROLL_MAX <= r <= ROLL_MAX]
        best = None
        for r in cands:
            q, err = self.kin.ik(centre, pitch, r, self.open_angle)
            if err > 0.005:
                continue
            h = self.kin.jaw_heading()
            along = np.array([math.cos(h), math.sin(h)])
            moving = np.array(xy, float) + (DUPLO_WIDTH / 2 + 0.04) * along
            score = 0.0 if prefer_toward is None else float(np.linalg.norm(moving - prefer_toward))
            if best is None or score < best[0] - 0.005:
                best = (score, r, h, along)
        if best is None:
            raise Failure('grasp plan: pose unreachable')
        _, r, h, along = best
        return r, h, along, np.array(xy, float) - (width / 2 + self.grasp_margin) * along

    def reset_block(self, n):
        self._in_reset = True
        try:
            return self._reset_block(n)
        finally:
            self._in_reset = False

    def _reset_block(self, n):
        """Pick the block out of the bowl and put it down somewhere random on the table, with a random
        heading. Not recorded. Raises Failure if there is nothing to do or the pick fails."""
        img = self.fresh_image()
        bowl = self.find_bowl(img)
        if bowl is None:
            raise Failure('reset: bowl not seen')
        z0 = self.bowl_floor_z
        det = self.per.find_block_in_bowl(img, bowl.xy, self.bowl_radius, z0 + DUPLO_HEIGHT)
        use_look = self.wcam is not None and self.bowl_look
        if self.truth_topic:
            # sim: its container is light grey, which the brightness detector cannot tell from the
            # block, and the reset is not part of the demonstration, so take the true pose
            self.truth_note()
            if self.truth is not None and self.truth_yaw is not None:
                from so100_expert.perception import Detection
                pt = self.truth[0].point
                det = Detection(np.array([pt.x, pt.y]), math.radians(self.truth_yaw), det.pixel if det else (0.0, 0.0), det.area_px if det else 0, (0.0, 0.0))
                use_look = False
        if det is None:
            raise Failure('reset: no block seen in the bowl')
        self.show(self.dbg_overhead, self.per.annotate(img, det, bowl), 'reset%03d_before' % n)
        pitch = self.bowl_pick_pitch_deg
        roll, h, along, tip_xy = self.grasp_plan(det.xy, det.yaw, pitch, z0, prefer_toward=bowl.xy)
        self.log.info('reset %d: block in the bowl at (%.3f, %.3f) yaw %.0f deg, %d px; roll %.2f%s' % (
            n, det.xy[0], det.xy[1], math.degrees(det.yaw), det.area_px, roll, self.truth_note()))
        speed = self.speed
        block_xy = det.xy.copy()
        if use_look:
            q_look, err, _ = self.look_pose(block_xy, z0 + 0.12, pitch, roll, self.home, z0=z0)
            if err <= 0.02 and not self.kin.check(q_look, self.floor):
                self.move(q_look, speed=speed)
                seen, d2, whole = self.wrist_look(block_xy, det.yaw, 'reset%03d_look' % n, z0=z0)
                if seen is not None and np.linalg.norm(seen - block_xy) <= self.servo_max:
                    self.log.info('reset: wrist look moved the estimate %.1f mm' % (np.linalg.norm(seen - block_xy) * 1000))
                    tip_xy = tip_xy + (seen - block_xy)
                    block_xy = seen
        hover_z = z0 + DUPLO_HEIGHT + 0.06
        q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle)
        if err > 0.003 and pitch != self.pitch_deg:
            # straight down is out of reach at the far side of the bowl: use the normal pitch there
            pitch = self.pitch_deg
            roll, h, along, tip_xy2 = self.grasp_plan(block_xy, det.yaw, pitch, z0, prefer_toward=bowl.xy)
            tip_xy = tip_xy2
            q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle)
            self.log.info('reset: straight down unreachable here; picking at %.0f deg' % pitch)
        if err > 0.003:
            raise Failure('reset: hover pose unreachable (%.1f mm)' % (err * 1000))
        self.move(q_hover, speed=speed)
        # the in-bowl estimate is the roughest (the floor height is a guess, the bowl tints the block),
        # so when the jaws close on air try again 12 mm inward, then 12 mm outward of the first spot:
        # the same touch-steered search that made the table grasp reliable
        for attempt, shift in enumerate((0.0, 0.012, -0.024)):
            if shift:
                self.set_gripper(q, self.open_angle, 0.4)
                self.move(q_hover, speed=speed, floor=-0.05)
                tip_xy = tip_xy + shift * along
                q_hover, err = self.kin.ik([*tip_xy, hover_z], pitch, roll, self.open_angle, seed=q_hover)
                if err > 0.003:
                    break
                self.log.warning('reset: closed on air; trying %.0f mm %s' % (abs(shift) * 1000, 'inward' if shift > 0 else 'outward'))
                self.move(q_hover, speed=speed)
            q, z = self.descend(tip_xy, hover_z, z0 - 0.03, pitch, roll, self.open_angle)
            if self.last_contact[0] is None:
                self.log.warning('reset: no contact down to %.3f; closing there' % z)
            else:
                z_meas = self.tip_z_measured()
                z = (z if z_meas > z else z_meas) + 0.004
                q, _ = self.kin.ik([*tip_xy, z], pitch, roll, self.open_angle, seed=q)
                self.hold(q, 0.2)
            q = self.set_gripper(q, GRIPPER_CLOSED, until_still=True)
            grip = float(self.q[5])
            if grip > self.air_below():
                break
        self.show(self.dbg_wrist, self.fresh_wrist_image(), 'reset%03d_grasp_wrist' % n)
        if not (self.air_below() < grip < self.grip_max):
            self.set_gripper(q, self.open_angle, 0.4)
            self.move(q_hover, speed=speed, floor=-0.05)
            self.move(self.home, speed=speed)
            raise Failure('reset: grasp %s (gripper %.3f rad)' % ('closed on air' if grip <= self.air_below() else 'closed on more than the block', grip))
        q_lift, _ = self.kin.ik([*tip_xy, self.carry_z], pitch, roll, GRIPPER_CLOSED, seed=q)
        self.move(q_lift, speed=self.carry_speed, floor=-0.05)
        if float(self.q[5]) <= self.air_below():
            raise Failure('reset: block lost during the lift')
        self.log.info('reset: picked the block out of the bowl (gripper %.3f rad)%s' % (float(self.q[5]), self.truth_note()))
        self.note_side('reset', float(self.q[5]))
        try:
            plan = self.put_down_plan(bowl, q_lift)
        except Failure as e:
            self.set_gripper(q_lift, self.open_angle, 0.6)   # still over the bowl: let it fall back in, deliberately
            raise Failure('reset: %s' % e)
        self.put_down(plan, 'reset')
        self.show(self.dbg_overhead, self.fresh_image(), 'reset%03d_after' % n)

    def roll_near(self, xy, pitch, jaw_heading, seed=None):
        """(wrist roll, the jaw heading it gives) with the jaw tip at xy: of the two rolls that line the
        jaws up with the heading (kin.roll_for_heading takes the smaller, which changes sides from one
        place to the next), the one that points them along it and not against it, when the wrist has it."""
        p3 = [xy[0], xy[1], DUPLO_HEIGHT / 2]
        r = self.kin.roll_for_heading(p3, pitch, jaw_heading)
        best = None
        for c in (r, r + math.pi, r - math.pi):
            if abs(c) > ROLL_MAX:
                continue
            self.kin.ik(p3, pitch, c, GRIPPER_CLOSED, seed=seed)
            h = self.kin.jaw_heading()
            miss = abs(np.angle(np.exp(1j * (h - jaw_heading))))
            if best is None or miss < best[0] - 1e-3:
                best = (miss, c, h)
        return best[1], best[2]

    def put_down_plan(self, bowl, seed):
        """Where the held block goes down: the given place (reset_to) or a random reachable spot in
        reset_area clear of the bowl, with a random heading. Returns (at, xy, heading, roll, z_above,
        q_above): the block's place, the fixed jaw tip's place, the jaw heading, and the pose above it.
        Raises Failure when nothing can be reached."""
        # The pick out of the bowl is straight down (camera bracket clear of the bowl wall); the put-down
        # uses the normal grasp pitch, since straight down cannot reach most of the table at carry height
        # (3 Dec: every put-down failed "no reachable spot" with the pick's pitch)
        pitch = self.pitch_deg
        x0, x1, y0, y1 = self.reset_area
        given = bool(self.reset_to[0] or self.reset_to[1])
        xy = None
        for attempt in range(1 if given else 30):
            if given:      # the jaws close across the block's width: their heading is a quarter turn from its long side
                at = np.array(self.reset_to[:2], float)
                heading = math.radians(self.reset_to[2]) + math.pi / 2
                r0 = self.kin.roll_for_heading([*at, DUPLO_HEIGHT / 2], pitch, heading)
                self.kin.ik([*at, 0.004], pitch, r0, GRIPPER_CLOSED, seed=seed)
                h0 = self.kin.jaw_heading()      # the heading asked for or its opposite, whichever the wrist reaches
                for _ in range(2):               # the tip goes a lead short of the place, the jaws the same way round there
                    xy = at - self.reset_lead * np.array([math.cos(h0), math.sin(h0)])
                    roll2, h_act = self.roll_near(xy, pitch, h0, seed)
                    if abs(np.angle(np.exp(1j * (h_act - h0)))) < 0.3:
                        break
                    h0 = h_act
            else:
                xy = at = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
                if np.linalg.norm(xy - bowl.xy) < self.bowl_radius + 0.08:
                    continue
                heading = self.rng.uniform(-math.pi, math.pi)
                roll2 = self.kin.roll_for_heading([*xy, DUPLO_HEIGHT / 2], pitch, heading)
            z_above = self.carry_z
            q_above, err = self.kin.ik([*xy, z_above], pitch, roll2, GRIPPER_CLOSED, seed=seed)
            while given and err > 0.0015 and z_above > 0.115:
                # a given place may lie at the edge of what the arm reaches at carry height with this
                # pitch (a third of the reset area on 10 Dec): come in over it lower, still well above the bowl's rim
                z_above -= 0.01
                q_above, err = self.kin.ik([*xy, z_above], pitch, roll2, GRIPPER_CLOSED, seed=seed)
            if err > 0.0015:     # the descent re-solves every step and gives up above 2 mm
                continue
            q_down, err = self.kin.ik([*xy, 0.004], pitch, roll2, GRIPPER_CLOSED, seed=q_above)
            if err > 0.0015 or self.kin.check(q_down, -0.01):
                continue
            return at, xy, heading, roll2, z_above, q_above
        raise Failure('(%.3f, %.3f) cannot be reached' % (xy[0], xy[1]) if given else 'no reachable spot in reset_area')

    def lower_and_release(self, xy, roll2, z_above, q_above):
        """Carry the held block over xy, lower it until it meets the table and open. Returns the pose and
        the tip height at which the jaws let go."""
        pitch = self.pitch_deg
        self.move(q_above, speed=self.carry_speed, floor=-0.01)
        q, z = self.descend(xy, z_above, -0.02, pitch, roll2, GRIPPER_CLOSED)
        if self.last_contact[0] is not None and self.tip_z_measured() > 0.015:
            # the block's bottom is 4 mm below the tip, so a touch this high is a load transient, not
            # the table; released from there the block fell on its side (3 Dec). Carry on down.
            self.log.info('put-down: contact at measured tip z %.3f is too high to be the table; continuing' % self.tip_z_measured())
            self.hold(q, 0.3)
            q, z = self.descend(xy, z, -0.02, pitch, roll2, GRIPPER_CLOSED)
        if self.last_contact[0] is not None:
            # ease the push off before opening: pressed into the table at full chain deflection and
            # then dragged sideways, the block ended on its side (3 Dec)
            z_meas = self.tip_z_measured()
            z = (z if z_meas > z else z_meas) + 0.004
            q, _ = self.kin.ik([*xy, z], pitch, roll2, GRIPPER_CLOSED, seed=q)
            self.hold(q, 0.2)
        self.set_gripper(q, self.open_angle, until_still=True)
        return q, z

    def put_down(self, plan, what):
        """Carry the held block to the planned place, lower it to the table, let go and go home.

        With place_tol > 0 the overhead camera then checks where the block lies. Where in the jaws the
        block is held along its length is not known to better than 2 to 3 cm (10 Dec: the put-downs
        missed by 5 to 29 mm, nearly all of it across the jaws), but the overhead camera sees where it
        ended. So a block that lies too far from its place is picked up again blind, exactly where the
        jaws let go of it: it then sits in them as it did before, and put down with the jaw tip shifted
        by the miss it lands on its place."""
        at, xy, heading, roll2, z_above, q_above = plan
        pitch = self.pitch_deg
        speed = self.speed
        tries = self.place_tries if self.place_tol > 0 else 0
        want_yaw = heading - math.pi / 2      # the block's long side; the jaw heading below changes with the corrections
        for go in range(tries + 1):
            q, z = self.lower_and_release(xy, roll2, z_above, q_above)
            self.kin.set(q)
            h_rel = self.kin.jaw_heading()
            xy_up = xy + self.put_step * np.array([math.cos(h_rel), math.sin(h_rel)])
            q_side, err = self.kin.ik([*xy_up, z + (0.010 if self.put_step > 0 else 0.002)], pitch, roll2, self.open_angle, seed=q)
            if err < 0.005:
                self.move(q_side, speed=speed, floor=-0.02)
            else:
                xy_up = xy
            q_up, _ = self.kin.ik([*xy_up, self.carry_z], pitch, roll2, self.open_angle, seed=q)
            self.move(q_up, speed=speed, floor=-0.02)
            self.move(self.home, speed=speed)
            self.sleep(0.3)
            self.log.info('%s: block put down near (%.3f, %.3f) heading %.0f deg, released at tip z %.3f%s' % (what, at[0], at[1], math.degrees(heading), z, self.truth_note()))
            if not tries:
                return
            img = self.fresh_image()
            bowl = self.find_bowl(img)
            blk = self.per.find_block(img, exclude_xy=bowl.xy if bowl else None, exclude_radius=self.bowl_radius + 0.03)
            if blk is None:
                self.log.warning('%s: block not seen on the table after the put-down' % what)
                return
            miss = blk.xy - at
            turned = (blk.yaw - want_yaw + math.pi / 2) % math.pi - math.pi / 2     # the block looks the same turned half round
            near = np.linalg.norm(miss) <= self.place_tol and abs(turned) <= math.radians(self.place_yaw_tol_deg)
            self.log.info('%s: block lies at (%.3f, %.3f) yaw %.0f deg: %.0f mm from its place, turned %.0f deg%s' % (
                what, blk.xy[0], blk.xy[1], math.degrees(blk.yaw), np.linalg.norm(miss) * 1000, math.degrees(turned),
                '' if near else '; left there' if go == tries else '; picking it up again'))
            if near or go == tries:
                return
            # back to where the jaws let go, the fixed jaw a margin clear of the block's side as for any
            # grasp; closing pushes the block against it again
            along = np.array([math.cos(h_rel), math.sin(h_rel)])
            xy_g = xy - self.grasp_margin * along
            q_g, err = self.kin.ik([*xy_g, z_above], pitch, roll2, self.open_angle, seed=q_above)
            if err > 0.003:
                self.log.warning('%s: cannot get back over the block (%.1f mm); left there' % (what, err * 1000))
                return
            self.move(q_g, speed=speed)
            # to the table and 4 mm back up before closing, as for any grasp: closed with the tip on the
            # table the block's bottom is level with the tip, the next put-down presses the jaws into the
            # table and the block is shoved aside as they let go (sim, 10 Dec: 11 mm became 17 and 25)
            q, zg = self.descend(xy_g, z_above, z - 0.02, pitch, roll2, self.open_angle)
            if self.last_contact[0] is not None:
                z_meas = self.tip_z_measured()
                zg = (zg if z_meas > zg else z_meas) + 0.004
                q, _ = self.kin.ik([*xy_g, zg], pitch, roll2, self.open_angle, seed=q)
                self.hold(q, 0.2)
            q = self.set_gripper(q, GRIPPER_CLOSED, until_still=True)
            grip = float(self.q[5])
            if not (self.air_below() < grip < self.grip_max):
                self.set_gripper(q, self.open_angle, 0.4)
                self.move(q_g, speed=speed, floor=-0.02)
                self.move(self.home, speed=speed)
                raise Failure('%s: picking the block up again %s (gripper %.3f rad)' % (what, 'closed on air' if grip <= self.air_below() else 'closed on more than the block', grip))
            q_lift, _ = self.kin.ik([*xy_g, z_above], pitch, roll2, GRIPPER_CLOSED, seed=q)
            self.move(q_lift, speed=self.carry_speed, floor=-0.02)
            if float(self.q[5]) <= self.air_below():
                self.move(self.home, speed=speed)
                raise Failure('%s: the block slipped out when picked up again (gripper %.3f rad when closed)' % (what, grip))
            self.log.info('%s: picked up again where it was let go (gripper %.3f rad)%s' % (what, float(self.q[5]), self.truth_note()))
            # the block landed at blk.xy with the tip at xy: it will land the same way off the tip again,
            # turned with the jaws if their heading changes
            off = blk.xy - xy
            heading2 = heading - turned if abs(turned) > math.radians(self.place_yaw_tol_deg) else heading
            h_want = h_rel + (heading2 - heading)
            for _ in range(2):
                d = h_want - h_rel
                xy2 = at - np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]]) @ off
                r2, h_act = self.roll_near(xy2, pitch, h_want, q_lift)
                if abs(np.angle(np.exp(1j * (h_act - h_want)))) < 0.3:
                    break
                h_want = h_act      # here the wrist only has the jaws the other way round: the block's offset turns with them
            z2 = self.carry_z
            q2, err = self.kin.ik([*xy2, z2], pitch, r2, GRIPPER_CLOSED, seed=q_lift)
            while err > 0.0015 and z2 > 0.115:
                z2 -= 0.01
                q2, err = self.kin.ik([*xy2, z2], pitch, r2, GRIPPER_CLOSED, seed=q_lift)
            q_down, err_down = self.kin.ik([*xy2, 0.004], pitch, r2, GRIPPER_CLOSED, seed=q2)
            if err > 0.0015 or err_down > 0.0015 or self.kin.check(q_down, -0.01):
                self.log.warning('%s: the corrected put-down at (%.3f, %.3f) is out of reach; putting the block back where it lay' % (what, xy2[0], xy2[1]))
                xy, q_above = xy_g, q_lift      # straight down again; one more look, no more corrections
                tries = go + 1
                continue
            xy, heading, roll2, z_above, q_above = xy2, heading2, r2, z2, q2

    def run(self):
        self.log.info('scene %s' % self.scene)
        while self.q is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        self.fresh_image()
        if not self.truth_topic:
            # real arm: a simulator on the same ROS graph publishes camera_info, images and joint states
            # under names that collide with the real ones (4 Dec: a leftover sim skewed every estimate).
            # Checked after the first state and image, so discovery has had time to see it.
            self.sleep(1.5)
            sim = [n for n, _ in self.get_topic_names_and_types() if n.startswith('/sim/')]
            sim += [n for n in self.get_node_names() if n == 'so100_sim']
            if sim:
                raise SystemExit('a simulator is running on this ROS graph (%s): stop it (~/claude-scratch/stop_sim.sh) before driving the real arm' % ', '.join(sim[:3]))
        if self.move_block:
            if not (self.reset_to[0] or self.reset_to[1]):
                raise SystemExit('move_block needs reset_to (x, y, block yaw in degrees)')
            self.record = False
        if self.dry_run:
            self.record = False
        else:
            self.enable(True)
        if any(self.touch_test):
            try:
                self.touch_table(np.array(self.touch_test, float))
            except Failure as e:
                self.log.warning('touch test FAILED: %s' % e)
                self.move(self.home)
            self.log.info('touch test done. Follower is holding at home.')
            return
        if self.reset_cli is not None:      # sim: the block may still be in the container from a previous run
            try:
                self.call(self.reset_cli, Trigger.Request())
                self.sleep(1.5)
            except Failure as e:
                self.log.warning('reset: %s' % e)
        ok = fail = 0
        if self.robot_reset and self.episodes == 0:
            try:
                self.reset_block(0)
            except Failure as e:
                self.log.warning('reset FAILED: %s' % e)
                self.move(self.home)
            self.log.info('reset done. Follower is holding at home.')
            return
        for n in range(self.episodes):
            episode_ok = False
            try:
                grip, z = self.episode(n)
                ok += 1
                episode_ok = True
                self.log.info('episode %d SUCCESS (%d/%d so far)' % (n, ok, n + 1))
                self.recorder('save')
            except Failure as e:
                fail += 1
                self.log.warning('episode %d FAILED: %s' % (n, e))
                try:
                    self.recorder('discard')
                    self.move(self.home)
                except Failure as e2:
                    self.log.warning('recovery: %s' % e2)
            reset_done = False
            if self.robot_reset and n + 1 < self.episodes and episode_ok:
                for go in range(2):     # the block stays in the bowl after a failed reset, so try again once
                    try:
                        self.reset_block(n)
                        reset_done = True
                        break
                    except Failure as e:
                        self.log.warning('reset %d FAILED: %s' % (n, e))
                        try:
                            self.move(self.home)
                        except Failure as e2:
                            self.log.warning('recovery: %s' % e2)
                if not reset_done and self.reset_cli is None:
                    self.log.warning('reset failed twice: the block is still in the bowl, waiting for someone to put it on the table')
            if self.reset_cli is not None and n + 1 < self.episodes and not reset_done:
                try:
                    self.call(self.reset_cli, Trigger.Request())
                    self.sleep(1.5)
                except Failure as e:
                    self.log.warning('reset: %s' % e)
            if n + 1 < self.episodes:
                self.sleep(1.0)
        if self.record and self.finish_recorder:
            try:
                self.recorder('finish')
            except Failure as e:
                self.log.warning('finish: %s' % e)
        self.log.info('done: %d succeeded, %d failed. Follower is holding at home; park it and run '
                      'ros2 service call %s std_srvs/srv/SetBool "{data: false}"' % (ok, fail, self.enable_service))


def main(args=None):
    rclpy.init(args=args)
    node = Expert()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info('interrupted; follower keeps holding')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
