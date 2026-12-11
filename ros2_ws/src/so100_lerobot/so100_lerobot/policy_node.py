"""Run a checkpoint from train_act.py (plain ACT or vACT+) on the arm (real or sim), closing the loop over ROS.

    tools/policy.sh real outputs/train/<run>/final                 # drives the follower
    tools/policy.sh real outputs/train/<run>/final -p dry_run:=true  # predicts, publishes /policy/action, commands nothing
    tools/policy.sh sim  outputs/train/<run>/final
    tools/policy.sh real outputs/train/<run>/final -p target_xy:=0.25,0.10   # a checkpoint with the coordinate token: the block's place, m

Observation: the cameras named in the checkpoint's training metadata (RGB, as recorded) and the
follower's joint positions in radians, in the recorded order; the policy's own pre/post processors
do the normalisation. Output: joint positions in radians on the follower's command topic, once per
tick, straight from the policy's action queue (`n_action_steps` actions per chunk, then replan).

Safety: the first command is reached by interpolating from the arm's current pose over
`ramp_steps` ticks; after that each joint may move at most `max_step` rad per tick; the run stops
after `max_steps` ticks or on `/policy/stop`, holding the last command. The follower driver's own
velocity cap and torque limit remain underneath.

Needs lerobot and torch, so it runs with the venv interpreter (tools/policy.sh), like the recorder.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

REPO_ROOT = Path(__file__).resolve().parents[4] if (Path(__file__).resolve().parents[4] / 'tools').exists() \
    else Path(os.environ.get('SO100_REPO', os.path.expanduser('~/git/ros-so100')))
sys.path.insert(0, str(REPO_ROOT / 'tools' / 'training'))
from act_io import COORD_KEY, coord_obs, load_act, load_metadata  # noqa: E402

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy')
        p = lambda name, default: self.declare_parameter(name, default).get_parameter_value()  # noqa: E731
        g = lambda name, default: getattr(p(name, default), {str: 'string_value', float: 'double_value', int: 'integer_value', bool: 'bool_value'}[type(default)])  # noqa: E731
        self.checkpoint = g('checkpoint', '')
        self.device = g('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.state_topic = g('state_topic', '/follower/joint_states')
        self.command_topic = g('command_topic', '/follower/joint_command')
        self.enable_service = g('enable_service', '/follower/enable')
        cams = g('cameras', 'overhead_cam:/overhead_cam/image_raw,wrist_cam:/wrist_cam/image_raw')
        self.rate = g('rate', 30.0)
        self.task = g('task', '')
        self.dry_run = g('dry_run', False)
        self.autostart = g('autostart', True)
        self.max_steps = g('max_steps', 1500)          # 50 s at 30 Hz
        self.max_step = g('max_step', 0.05)            # rad per tick per joint after the ramp (1.5 rad/s)
        self.ramp_steps = g('ramp_steps', 30)
        self.n_action_steps = g('n_action_steps', 0)   # 0: the checkpoint's (the whole chunk); smaller replans more often
        # Actions carried out from the first plan (0: as n_action_steps). The demonstrations rest for their first
        # second, so a policy that looks again after 25 actions has only been told to stay, sees the same pictures
        # and stays for good (E31); a first plan of 50 takes the arm away from its rest pose.
        self.first_action_steps = g('first_action_steps', 0)
        # > 0: a look at every tick, the overlapping plans averaged (ACT's temporal ensembling; 0.01 in the ACT paper).
        # Old plans keep their say, so a pause in the demonstrations is carried through.
        self.ensemble = g('ensemble', 0.0)
        # "x,y" in metres on the mat: the block's place, for a checkpoint trained with the coordinate token
        # (train_act.py --coord); from the overhead detector on the arm, as in the demonstrations. Any other
        # checkpoint ignores it.
        self.target_xy = g('target_xy', '')
        self.stale = g('stale', 0.5)                   # s; older inputs pause the loop
        self.log_every = g('log_every', 5.0)           # s between progress lines
        if not self.checkpoint:
            raise SystemExit('checkpoint parameter is required')

        self.meta = load_metadata(self.checkpoint)
        overrides = {'n_action_steps': self.n_action_steps} if self.n_action_steps > 0 else None
        if self.ensemble > 0:
            overrides, self.first_action_steps = {'n_action_steps': 1, 'temporal_ensemble_coeff': float(self.ensemble)}, 0
        self.policy, self.pre, self.post = load_act(self.checkpoint, self.device, overrides=overrides)
        self.look_every = int(self.policy.config.n_action_steps)
        self.coord = None
        if self.meta.get('coord'):
            try:
                x, y = (float(v) for v in self.target_xy.split(','))
            except ValueError:
                raise SystemExit("this checkpoint takes the block's place: give -p target_xy:=<x>,<y> (metres), got %r" % self.target_xy)
            self.coord = coord_obs(self.meta, x, y)
            self.get_logger().info("coordinate token: block at %.3f, %.3f m -> %s" % (x, y, np.round(self.coord.squeeze(0).numpy(), 3).tolist()))
        self.cameras = self.meta['cameras']
        topics = dict(c.split(':', 1) for c in cams.split(',') if ':' in c)
        missing = [c for c in self.cameras if c not in topics]
        if missing:
            raise SystemExit('no topic given for camera(s) %s (cameras parameter)' % missing)
        self.state_names = [n.split('.')[0] for n in self.meta['state_names']]
        if not self.task:
            self.task = self.meta.get('task', 'Pick up the Duplo block and place it in the bowl')
        self.get_logger().info('checkpoint %s (step %s, %s episodes of %s): cameras %s, state %s, task %r, device %s%s' % (
            self.checkpoint, self.meta.get('step'), self.meta.get('total_episodes'), self.meta.get('dataset_repo_id'),
            self.cameras, self.state_names, self.task, self.device, ', DRY RUN' if self.dry_run else ''))

        self.q = None
        self.q_time = 0.0
        self.images = {c: None for c in self.cameras}
        self.create_subscription(JointState, self.state_topic, self._on_state, 1)
        for c in self.cameras:
            self.create_subscription(Image, topics[c], lambda m, k=c: self._on_image(k, m), qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(JointState, self.command_topic, 1)
        self.act_pub = self.create_publisher(JointState, '/policy/action', 1)
        self.status_pub = self.create_publisher(String, '/policy/status', 1)
        self.create_service(Trigger, '/policy/start', self._srv_start)
        self.create_service(Trigger, '/policy/stop', self._srv_stop)
        self.enable_cli = self.create_client(SetBool, self.enable_service) if self.enable_service and not self.dry_run else None

        self.running = False
        self.step = 0
        self.last_cmd = None
        self.ramp_from = None
        self.t_infer = []
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        if self.autostart:
            self._start()

    # ---- inputs ---------------------------------------------------------------------------------
    def _on_state(self, m):
        d = dict(zip(m.name, m.position))
        if all(n in d and np.isfinite(d[n]) for n in self.state_names):
            self.q = np.array([d[n] for n in self.state_names], np.float32)
            self.q_time = time.time()

    def _on_image(self, key, m):
        a = np.frombuffer(bytes(m.data), np.uint8)
        if m.encoding in ('rgb8', 'bgr8'):
            a = a.reshape(m.height, m.width, 3)
            rgb = a[:, :, ::-1] if m.encoding == 'bgr8' else a
        elif m.encoding == 'mono8':
            rgb = np.repeat(a.reshape(m.height, m.width, 1), 3, axis=2)
        else:
            return
        self.images[key] = (rgb, time.time())

    # ---- control --------------------------------------------------------------------------------
    def _srv_start(self, req, resp):
        self._start()
        resp.success, resp.message = True, 'started'
        return resp

    def _srv_stop(self, req, resp):
        self._stop('stopped by service')
        resp.success, resp.message = True, 'stopped'
        return resp

    def _start(self):
        if self.first_action_steps > 0:      # the queue is made at reset and must hold the longer of the two
            self.policy.config.n_action_steps = max(self.first_action_steps, self.look_every)
            self.policy.reset()
            self.policy.config.n_action_steps = self.first_action_steps
        else:
            self.policy.reset()
        self.step = 0
        self.ramp_from = None
        self.last_cmd = None
        if self.enable_cli is not None:
            if self.enable_cli.wait_for_service(timeout_sec=5.0):
                self.enable_cli.call_async(SetBool.Request(data=True))
            else:
                self.get_logger().warning('enable service %s not available' % self.enable_service)
        self.running = True
        self.get_logger().info('running: %d ticks at %.0f Hz, a look every %d actions%s%s' % (
            self.max_steps, self.rate, self.look_every,
            ' (plans averaged, ensemble %g)' % self.ensemble if self.ensemble > 0 else ' (the first plan: %d)' % self.first_action_steps if self.first_action_steps > 0 else '',
            ' (dry run, no commands)' if self.dry_run else ''))

    def _stop(self, why):
        if self.running:
            self.get_logger().info('%s after %d ticks; holding the last command. Inference %.0f ms median' % (
                why, self.step, 1000 * float(np.median(self.t_infer)) if self.t_infer else 0.0))
        self.running = False

    def _tick(self):
        now = time.time()
        fresh = self.q is not None and now - self.q_time < self.stale and all(
            self.images[c] is not None and now - self.images[c][1] < self.stale for c in self.cameras)
        self.status_pub.publish(String(data='%s step %d%s' % ('running' if self.running else 'idle', self.step, '' if fresh else ', waiting for inputs')))
        if not self.running:
            return
        if not fresh:
            if self.step == 0 and int(now) % 5 == 0:
                self.get_logger().info('waiting for inputs: state %s, images %s' % (
                    'ok' if self.q is not None else 'none', {c: (self.images[c] is not None) for c in self.cameras}))
            return
        obs = {'observation.state': torch.from_numpy(self.q).unsqueeze(0)}
        for c in self.cameras:
            rgb = self.images[c][0]
            obs['observation.images.' + c] = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        obs['task'] = [self.task]
        if self.coord is not None:
            obs[COORD_KEY] = self.coord
        t0 = time.time()
        with torch.no_grad():
            a = self.post(self.policy.select_action(self.pre(obs))).squeeze(0).float().cpu().numpy()
        self.t_infer.append(time.time() - t0)
        if self.step == 0 and self.first_action_steps > 0:
            self.policy.config.n_action_steps = self.look_every      # every plan after the first
        target = a.astype(np.float64)
        # ramp in from where the arm is, then rate-limit every joint
        if self.last_cmd is None:
            self.ramp_from = self.q.astype(np.float64).copy()
            self.last_cmd = self.ramp_from.copy()
        if self.step < self.ramp_steps:
            alpha = (self.step + 1) / self.ramp_steps
            cmd = self.ramp_from + alpha * (target - self.ramp_from)
        else:
            cmd = target
        cmd = self.last_cmd + np.clip(cmd - self.last_cmd, -self.max_step, self.max_step)
        self.last_cmd = cmd
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.state_names)
        msg.position = [float(v) for v in cmd]
        msg.velocity = [float(v) for v in target]      # the raw prediction rides along for inspection
        self.act_pub.publish(msg)
        if not self.dry_run:
            self.cmd_pub.publish(msg)
        self.step += 1
        if self.step == 1 or self.step % max(1, int(self.rate * self.log_every)) == 0:
            self.get_logger().info('step %d: state %s  raw %s  cmd %s  infer %.0f ms' % (
                self.step, np.round(self.q, 3), np.round(target, 3), np.round(cmd, 3), 1000 * self.t_infer[-1]))
        if self.step >= self.max_steps:
            self._stop('max_steps reached')


def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception as e:      # SIGTERM lands as an RCLError from inside spin ("context is not valid")
        if 'rcl_shutdown' not in str(e) and 'not valid' not in str(e):
            raise
    finally:
        node._stop('shutdown')
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
