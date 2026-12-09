#!/usr/bin/env python3
"""MuJoCo backend for the SO100 pipeline (docs/ros2-pipeline.md, decision 6).

Presents the same topics as the real arm will:

    subscribes  /joint_command               sensor_msgs/JointState  position targets, rad
    publishes   /joint_states                sensor_msgs/JointState  every frame (90 Hz)
                /wrist_cam/image_rect        sensor_msgs/Image rgb8  30 Hz
                /overhead_cam/image_rect     (+ camera_info for each)
                /sim/target_truth            geometry_msgs/PointStamped, latched
    service     /sim/reset                   std_srvs/Trigger, re-randomises the block

Physics runs against the wall clock. With vr:=true the loop is paced by the headset and the
scene is rendered there too; otherwise a 90 Hz sleep paces it.

Two things are modelled on the real bench (docs/experiments.md E16, E17):

  look            how the cameras see the scene (so100_sim/look.py). 'bench' (default): no lamp on the
                  cameras, a photo of the real empty bench behind the overhead camera. 'bench_dark': the
                  same with the wrist camera darkened to the real one's tone. 'scene': the scene file as
                  it is, as rendered until 8 Dec 2026.
  max_velocity,   the real driver's setpoint limits (so100_telemetry joint_state_publisher.drive): the
  max_lag         position sent to the actuators moves towards the command at no more than max_velocity
                  rad/s and never leads the measured joint by more than max_lag rad, updated at 30 Hz.
                  0 switches a limit off; both 0: the command goes straight to the actuators.

Needs mujoco (and pyopenxr for VR), which live in ~/venvs/so100 rather than the system
Python, so start it with that interpreter (sim.launch.py does):

    ~/venvs/so100/bin/python -m so100_sim.sim_node --ros-args -p vr:=true
"""
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Float64
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger

JOINT_NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
CAMERAS = ['wrist_cam', 'overhead_cam']
DEFAULT_VR_TOOLS = os.path.expanduser('~/git/ros-so100/tools/vr')


class SimNode(Node):
    def __init__(self):
        super().__init__('so100_sim')
        self.use_vr = self.declare_parameter('vr', False).value
        self.scene_name = self.declare_parameter('scene', '').value
        self.floor = self.declare_parameter('floor', 'black').value
        self.rate_hz = self.declare_parameter('rate_hz', 90.0).value
        self.image_every = self.declare_parameter('image_every', 3).value
        self.width = self.declare_parameter('image_width', 640).value
        self.height = self.declare_parameter('image_height', 480).value
        self.block_pos_range = self.declare_parameter('block_pos_range', 0.02).value
        self.block_area = list(self.declare_parameter('block_area', [0.0, 0.0, 0.0, 0.0]).value)   # [x min, x max, y min, y max] (m): the block resets uniformly inside it; all zero: scene position +- block_pos_range
        from rcl_interfaces.msg import ParameterDescriptor
        self.block_yaw = float(self.declare_parameter('block_yaw', 1000.0, ParameterDescriptor(dynamic_typing=True)).value)   # degrees; < 1000 fixes the yaw on reset (diagnostics)
        self.block_side = self.declare_parameter('block_side', False).value   # lay the block on a long side on reset (19 mm across, 32 mm tall)
        self.mirror = self.declare_parameter('mirror', True).value
        self.look_spec = self.declare_parameter('look', 'bench').value
        any_number = ParameterDescriptor(dynamic_typing=True)    # 0 on the command line is an integer
        self.max_velocity = float(self.declare_parameter('max_velocity', 1.5, any_number).value)   # rad/s, the bench value (dual_arm.launch.py max_velocity:=1.5)
        self.max_lag = float(self.declare_parameter('max_lag', 0.2, any_number).value)             # rad
        self.drive_hz = float(self.declare_parameter('drive_hz', 30.0).value)          # the real driver's loop rate
        vr_tools = self.declare_parameter(
            'vr_tools_dir', os.environ.get('SO100_VR_TOOLS', DEFAULT_VR_TOOLS)).value

        # Scene loading and the VR renderer are shared with the stand-alone scripts in tools/vr.
        sys.path.insert(0, vr_tools)
        import mujoco
        import vr_common
        self.mujoco, self.vr_common = mujoco, vr_common

        self.model, self.data = vr_common.load_scene(
            self.scene_name or vr_common.DEFAULT_SCENE, floor=self.floor)
        m = self.model
        from so100_sim.look import Look
        self.look = Look(self.look_spec)
        self.look.apply_model(m)
        self.get_logger().info('look %s; driver limits: max_velocity %.2f rad/s, max_lag %.2f rad' % (
            self.look.name or 'scene', self.max_velocity, self.max_lag))
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.act = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES}
        self.aids = np.array([self.act[n] for n in JOINT_NAMES])
        # effort is published as a fraction of the actuator's force range, the shape of the real
        # driver's load reading (Feetech load register / 1000), so the same contact logic works on both
        self.force_max = np.array([m.actuator_forcerange[a][1] or 1.0 for a in self.aids])
        self.duplo_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'duplo')
        duplo_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'duplo_joint')
        self.duplo_qadr = m.jnt_qposadr[duplo_joint]
        self.duplo_vadr = m.jnt_dofadr[duplo_joint]
        self.qpos0 = self.data.qpos.copy()   # settled state from load_scene
        self.data.ctrl[self.aids] = self.data.qpos[self.qadr]
        self.command = self.data.qpos[self.qadr].copy()    # what /joint_command last asked for, by joint
        self.setpoint = self.command.copy()                 # what the actuators are given: the command through the driver limits
        self.joint_index = {self.act[n]: i for i, n in enumerate(JOINT_NAMES)}
        self.limited = self.max_velocity > 0 or self.max_lag > 0
        self.drive_every = max(1, int(round(1.0 / (self.drive_hz * m.opt.timestep))))
        self.sim_steps = 0

        self.lock = threading.Lock()
        self.pending = {}            # actuator id -> target, written by the subscriber thread
        self.reset_requested = False
        self.commands_seen = 0

        reliable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        best_effort = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(JointState, '/joint_states', reliable)
        self.truth_pub = self.create_publisher(PointStamped, '/sim/target_truth', latched)
        self.truth_yaw_pub = self.create_publisher(Float64, '/sim/target_truth_yaw', latched)
        self.image_pubs = {c: self.create_publisher(Image, f'/{c}/image_rect', best_effort)
                           for c in CAMERAS}
        self.info_pubs = {c: self.create_publisher(CameraInfo, f'/{c}/camera_info', best_effort)
                          for c in CAMERAS}
        self.create_subscription(JointState, '/joint_command', self.on_command, reliable)
        self.create_service(Trigger, '/sim/reset', self.on_reset)

        self.cam_ids = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMERAS}
        self.cam_renderer = None     # created on the render thread (owns a GL context)
        self.seg_renderer = None

    # ---- callbacks (executor thread) ----

    def on_command(self, msg):
        with self.lock:
            for name, pos in zip(msg.name, msg.position):
                if name in self.act and not math.isnan(pos):
                    self.pending[self.act[name]] = pos
            self.commands_seen += 1

    def on_reset(self, request, response):
        with self.lock:
            self.reset_requested = True
        response.success = True
        response.message = 'block will be re-randomised on the next frame'
        return response

    # ---- main loop (render thread) ----

    def reset_block(self):
        """Put the block back at its scene position plus a random XY offset and yaw."""
        a, v = self.duplo_qadr, self.duplo_vadr
        self.data.qpos[a:a + 7] = self.qpos0[a:a + 7]
        self.data.qvel[v:v + 6] = 0.0
        if any(self.block_area):
            x0, x1, y0, y1 = self.block_area
            self.data.qpos[a:a + 2] = [np.random.uniform(x0, x1), np.random.uniform(y0, y1)]
        else:
            r = self.block_pos_range
            self.data.qpos[a:a + 2] += np.random.uniform(-r, r, size=2)
        yaw = np.random.uniform(-math.pi, math.pi) if self.block_yaw >= 1000 else math.radians(self.block_yaw)
        cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
        if self.block_side:
            c4 = s4 = math.sqrt(0.5)   # yaw about z, then 90 deg about the block's long axis
            self.data.qpos[a + 3:a + 7] = [cz * c4, cz * s4, sz * s4, sz * c4]
            self.data.qpos[a + 2] = 0.016 + 0.002
        else:
            self.data.qpos[a + 3:a + 7] = [cz, 0.0, 0.0, sz]
        self.mujoco.mj_forward(self.model, self.data)
        self.publish_truth()

    def publish_truth(self, announce=True):
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base'   # the robot base body sits at the MuJoCo world origin
        p = self.data.xpos[self.duplo_body]
        msg.point.x, msg.point.y, msg.point.z = float(p[0]), float(p[1]), float(p[2])
        self.truth_pub.publish(msg)
        w, x, y, z = self.data.xquat[self.duplo_body]
        yaw = Float64()
        yaw.data = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        self.truth_yaw_pub.publish(yaw)
        if announce:
            self.get_logger().info('Block at x=%.3f y=%.3f' % (p[0], p[1]))

    def apply_inputs(self):
        with self.lock:
            pending, self.pending = self.pending, {}
            reset, self.reset_requested = self.reset_requested, False
        for aid, pos in pending.items():
            lo, hi = self.model.actuator_ctrlrange[aid]
            self.command[self.joint_index[aid]] = min(max(pos, lo), hi)
        if not self.limited:
            self.data.ctrl[self.aids] = self.command
        if reset:
            self.reset_block()

    def drive(self):
        """One tick of the real driver: move the setpoint towards the command, no faster than
        max_velocity and no further than max_lag from where the joint is, and give it to the actuators."""
        sp = self.command.copy()
        if self.max_velocity > 0:
            step = self.max_velocity * self.drive_every * self.model.opt.timestep    # the tick is a whole number of physics steps
            sp = self.setpoint + np.clip(sp - self.setpoint, -step, step)
        if self.max_lag > 0:
            q = self.data.qpos[self.qadr]
            sp = np.clip(sp, q - self.max_lag, q + self.max_lag)
        self.setpoint = sp
        self.data.ctrl[self.aids] = sp

    def publish_state(self, stamp):
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = JOINT_NAMES
        msg.position = self.data.qpos[self.qadr].tolist()
        msg.velocity = self.data.qvel[self.vadr].tolist()
        msg.effort = (self.data.actuator_force[self.aids] / self.force_max).tolist()
        self.state_pub.publish(msg)

    def camera_info(self, cam, stamp):
        from so100_expert.perception import scene_camera_matrix   # the cameras' intrinsics as the scene has them
        K = scene_camera_matrix(self.model, self.cam_ids[cam], self.width, self.height)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = cam
        info.width, info.height = self.width, self.height
        info.distortion_model = 'plumb_bob'
        info.d = [0.0] * 5
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def publish_images(self, stamp):
        if self.cam_renderer is None:
            self.cam_renderer = self.mujoco.Renderer(self.model, self.height, self.width)
        for cam in CAMERAS:
            self.cam_renderer.update_scene(self.data, camera=self.cam_ids[cam])
            rgb = self.look.frame(cam, self.cam_renderer.render(), lambda cam=cam: self.body_image(cam), self.model)
            img = Image()
            img.header.stamp = stamp
            img.header.frame_id = cam
            img.height, img.width = self.height, self.width
            img.encoding = 'rgb8'
            img.step = self.width * 3
            img.data = rgb.tobytes()
            self.image_pubs[cam].publish(img)
            self.info_pubs[cam].publish(self.camera_info(cam, stamp))
        self.publish_truth(announce=False)   # the block's current pose, with every image frame

    def body_image(self, cam):
        """Body id per pixel of a camera's view (-1: nothing), from a segmentation render."""
        mujoco = self.mujoco
        if self.seg_renderer is None:
            self.seg_renderer = mujoco.Renderer(self.model, self.height, self.width)
            self.seg_renderer.enable_segmentation_rendering()
        self.seg_renderer.update_scene(self.data, camera=self.cam_ids[cam])
        seg = self.seg_renderer.render()
        geom = np.clip(seg[:, :, 0], 0, self.model.ngeom - 1)
        return np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), self.model.geom_bodyid[geom], -1)

    def run(self):
        mujoco, model, data = self.mujoco, self.model, self.data
        vr = None
        if self.use_vr:
            vr = self.vr_common.VRRenderer(model, data, mirror=self.mirror)
            vr.init_all()
            self.get_logger().info(
                'VR up. X/A recentre, Y/B recentre in 5 s, thumbstick click = robot at controller.')
        self.publish_truth()
        max_steps = int(0.05 / model.opt.timestep)
        period = 1.0 / self.rate_hz
        debt, last = 0.0, time.perf_counter()
        frame, t_report, n_report = 0, last, 0
        try:
            while rclpy.ok():
                self.apply_inputs()
                now = time.perf_counter()
                debt += now - last
                last = now
                steps = min(int(debt / model.opt.timestep), max_steps)
                debt = min(debt - steps * model.opt.timestep, model.opt.timestep)
                for _ in range(steps):
                    if self.limited and self.sim_steps % self.drive_every == 0:
                        self.drive()
                    mujoco.mj_step(model, data)
                    self.sim_steps += 1

                stamp = self.get_clock().now().to_msg()
                self.publish_state(stamp)
                if frame % self.image_every == 0:
                    self.publish_images(stamp)
                frame += 1

                if vr is not None:
                    if not vr.render_frame():   # blocks in xrWaitFrame at the headset rate
                        break
                    vr.check_keyboard()
                else:
                    time.sleep(max(0.0, period - (time.perf_counter() - now)))

                n_report += 1
                if now - t_report > 5.0:
                    with self.lock:
                        cmds, self.commands_seen = self.commands_seen, 0
                    state = vr.session_state.name if vr is not None else 'no VR'
                    self.get_logger().info('%.1f loop/s | %.1f cmd/s | %s' % (
                        n_report / (now - t_report), cmds / (now - t_report), state))
                    t_report, n_report = now, 0
        finally:
            if vr is not None:
                vr.cleanup()


def main(args=None):
    rclpy.init(args=args)
    node = SimNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except Exception:
            if rclpy.ok():   # anything raised after shutdown is just the context going away
                raise

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        node.run()   # GL and OpenXR stay on the main thread
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
